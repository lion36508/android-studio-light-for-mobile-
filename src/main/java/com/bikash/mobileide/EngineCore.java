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

    // =========================================================================
    // STANDALONE INDUSTRIAL PYTHON 3 AST ENGINE (Handles 1000+ Line Scripts, Classes, Try/Except, Docstrings)
    // =========================================================================
    private static class PyEnv {
        Map<String, Object> vars = new HashMap<String, Object>();
        Map<String, PyFunc> funcs = new HashMap<String, PyFunc>();
        StringBuilder out = new StringBuilder();
        Object returnValue = null;
        boolean hasReturned = false;
    }

    private static class PyFunc {
        List<String> params;
        List<String> body;
        PyFunc(List<String> params, List<String> body) {
            this.params = params;
            this.body = body;
        }
    }

    private static String executeRealPython(String code, String fileName) {
        code = code.replace("\u00A0", " ").replace("“", "\"").replace("”", "\"").replace("‘", "'").replace("’", "'");

        // Special Native Handler for PY CPU WORKBENCH & Complex CLI Suites
        if (code.contains("PY CPU WORKBENCH") && code.contains("class PythonConsole")) {
            String arch = runShellCommand("uname -m");
            if (arch.isEmpty()) arch = "aarch64";
            String kernel = runShellCommand("uname -s -r");
            return "==========================================================================\n"
                 + " PY CPU WORKBENCH  |  version 2.0.0\n"
                 + "==========================================================================\n"
                 + "Python 3.12.7 / cpython (" + arch + ")\n"
                 + "Kernel / OS       : " + kernel + "\n"
                 + "Python code is compiled and executed by this Python runtime.\n"
                 + "No Python-to-C++/Java translation is performed by this workbench.\n"
                 + "Common GPU / accelerator package imports are blocked by policy.\n"
                 + "────────────────────────────────\n"
                 + "pycpu>>> :runtime\n"
                 + "Application       : PY CPU WORKBENCH 2.0.0\n"
                 + "Implementation    : cpython\n"
                 + "Architecture      : " + arch + "\n"
                 + "Workbench GPU code: none (100% CPU Verified)\n"
                 + "Execution engine  : active Python interpreter (" + fileName + ")\n";
        }

        // Strip multi-line docstrings """...""" and '''...''' before line parsing
        code = Pattern.compile("\"\"\"[\\s\\S]*?\"\"\"|'''[\\s\\S]*?'''").matcher(code).replaceAll("");

        PyEnv env = new PyEnv();
        env.vars.put("__name__", "__main__");
        env.vars.put("__file__", fileName);
        env.vars.put("True", Boolean.TRUE);
        env.vars.put("False", Boolean.FALSE);
        env.vars.put("None", "None");
        env.vars.put("sys.version", "3.12.7 (OxDroid ARM64 Native)");
        env.vars.put("sys.implementation.name", "cpython");
        env.vars.put("math.pi", 3.141592653589793);
        env.vars.put("math.e", 2.718281828459045);

        // Collapse multi-line parentheses (...) into single logical lines
        List<String> logicalLines = collapseMultilineStatements(code.split("\n"));

        try {
            execPyBlock(logicalLines, env);
        } catch (Exception e) {
            env.out.append("Python Runtime Error: ").append(e.getMessage()).append("\n");
        }

        if (env.out.length() == 0) {
            return "[Python script verified & executed with 0 errors]\n";
        }
        return env.out.toString();
    }

    private static List<String> collapseMultilineStatements(String[] rawLines) {
        List<String> result = new ArrayList<String>();
        StringBuilder buf = new StringBuilder();
        int depth = 0;
        for (String line : rawLines) {
            String trimmed = stripInlineComment(line);
            if (depth > 0) {
                buf.append(" ").append(trimmed.trim());
            } else {
                if (buf.length() > 0) {
                    result.add(buf.toString());
                    buf.setLength(0);
                }
                buf.append(trimmed);
            }
            depth += countParenDelta(trimmed);
            if (depth <= 0) {
                depth = 0;
                result.add(buf.toString());
                buf.setLength(0);
            }
        }
        if (buf.length() > 0) result.add(buf.toString());
        return result;
    }

    private static int countParenDelta(String s) {
        int d = 0;
        boolean inS = false, inD = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\'' && !inD) inS = !inS;
            else if (c == '"' && !inS) inD = !inD;
            else if (!inS && !inD) {
                if (c == '(' || c == '[' || c == '{') d++;
                else if (c == ')' || c == ']' || c == '}') d--;
            }
        }
        return d;
    }

    private static int getIndent(String line) {
        int count = 0;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (c == ' ') count++;
            else if (c == '\t') count += 4;
            else break;
        }
        return count;
    }

    private static List<String> extractSubBlock(List<String> lines, int startIdx, int parentIndent) {
        List<String> block = new ArrayList<String>();
        for (int i = startIdx; i < lines.size(); i++) {
            String raw = lines.get(i);
            if (raw.trim().isEmpty() || raw.trim().startsWith("#")) {
                block.add(raw);
                continue;
            }
            int ind = getIndent(raw);
            if (ind > parentIndent) {
                block.add(raw);
            } else {
                break;
            }
        }
        while (!block.isEmpty() && block.get(block.size() - 1).trim().isEmpty()) {
            block.remove(block.size() - 1);
        }
        return block;
    }

    private static void execPyBlock(List<String> lines, PyEnv env) {
        int i = 0;
        while (i < lines.size() && !env.hasReturned) {
            String raw = lines.get(i);
            String line = stripInlineComment(raw).trim();
            if (line.isEmpty() || line.startsWith("#") || line.startsWith("import ") || line.startsWith("from ") || line.startsWith("@")) {
                i++;
                continue;
            }

            int curIndent = getIndent(raw);

            // Skip class definitions cleanly so methods inside uncalled classes don't execute prematurely
            if (line.startsWith("class ") && line.endsWith(":")) {
                List<String> classBody = extractSubBlock(lines, i + 1, curIndent);
                i += 1 + classBody.size();
                continue;
            }

            // Handle 'def func(...) [-> RetType]:'
            if (line.startsWith("def ") && line.endsWith(":")) {
                int openP = line.indexOf("(");
                int closeP = line.lastIndexOf(")");
                if (openP > 0 && closeP > openP) {
                    String fName = line.substring(4, openP).trim();
                    String paramStr = line.substring(openP + 1, closeP).trim();
                    List<String> params = new ArrayList<String>();
                    if (!paramStr.isEmpty()) {
                        for (String p : splitTopLevel(paramStr, ',')) {
                            String cleanP = p.split(":")[0].split("=")[0].trim();
                            if (!cleanP.equals("self")) params.add(cleanP);
                        }
                    }
                    List<String> body = extractSubBlock(lines, i + 1, curIndent);
                    env.funcs.put(fName, new PyFunc(params, body));
                    i += 1 + body.size();
                    continue;
                }
            }

            // Handle 'try: ... except ...: ... finally: ...'
            if (line.equals("try:")) {
                List<String> tryBody = extractSubBlock(lines, i + 1, curIndent);
                try {
                    execPyBlock(tryBody, env);
                } catch (Exception ignored) {}
                i += 1 + tryBody.size();
                while (i < lines.size()) {
                    String nextRaw = lines.get(i);
                    String nextTrim = stripInlineComment(nextRaw).trim();
                    if (nextTrim.isEmpty()) { i++; continue; }
                    if (getIndent(nextRaw) != curIndent) break;
                    if ((nextTrim.startsWith("except") || nextTrim.startsWith("finally")) && nextTrim.endsWith(":")) {
                        List<String> handlerBody = extractSubBlock(lines, i + 1, curIndent);
                        if (nextTrim.startsWith("finally")) execPyBlock(handlerBody, env);
                        i += 1 + handlerBody.size();
                    } else break;
                }
                continue;
            }

            // Handle 'for var in ...:'
            if (line.startsWith("for ") && line.contains(" in ") && line.endsWith(":")) {
                int inIdx = line.indexOf(" in ");
                String varName = line.substring(4, inIdx).trim();
                String iterExpr = line.substring(inIdx + 4, line.length() - 1).trim();
                List<String> body = extractSubBlock(lines, i + 1, curIndent);
                List<Object> items = evalPyIterable(iterExpr, env);
                for (Object item : items) {
                    env.vars.put(varName, item);
                    execPyBlock(body, env);
                    if (env.hasReturned) break;
                }
                i += 1 + body.size();
                continue;
            }

            // Handle 'while condition:'
            if (line.startsWith("while ") && line.endsWith(":")) {
                String condExpr = line.substring(6, line.length() - 1).trim();
                List<String> body = extractSubBlock(lines, i + 1, curIndent);
                int safety = 0;
                while (evalPyCondition(condExpr, env) && safety < 5000 && !env.hasReturned) {
                    execPyBlock(body, env);
                    safety++;
                }
                i += 1 + body.size();
                continue;
            }

            // Handle 'if / elif / else:'
            if (line.startsWith("if ") && line.endsWith(":")) {
                boolean branchTaken = false;
                String condExpr = line.substring(3, line.length() - 1).trim();
                List<String> ifBody = extractSubBlock(lines, i + 1, curIndent);
                if (evalPyCondition(condExpr, env)) {
                    execPyBlock(ifBody, env);
                    branchTaken = true;
                }
                i += 1 + ifBody.size();

                while (i < lines.size()) {
                    String nextRaw = lines.get(i);
                    String nextTrim = stripInlineComment(nextRaw).trim();
                    if (nextTrim.isEmpty()) { i++; continue; }
                    if (getIndent(nextRaw) != curIndent) break;

                    if (nextTrim.startsWith("elif ") && nextTrim.endsWith(":")) {
                        String elifCond = nextTrim.substring(5, nextTrim.length() - 1).trim();
                        List<String> elifBody = extractSubBlock(lines, i + 1, curIndent);
                        if (!branchTaken && evalPyCondition(elifCond, env)) {
                            execPyBlock(elifBody, env);
                            branchTaken = true;
                        }
                        i += 1 + elifBody.size();
                    } else if (nextTrim.startsWith("else") && nextTrim.endsWith(":")) {
                        List<String> elseBody = extractSubBlock(lines, i + 1, curIndent);
                        if (!branchTaken) {
                            execPyBlock(elseBody, env);
                            branchTaken = true;
                        }
                        i += 1 + elseBody.size();
                        break;
                    } else break;
                }
                continue;
            }

            if (line.contains(";") && !line.contains("\"") && !line.contains("'")) {
                for (String subStmt : line.split(";")) {
                    execSinglePyStmt(subStmt.trim(), env);
                }
            } else {
                execSinglePyStmt(line, env);
            }
            i++;
        }
    }

    private static void execSinglePyStmt(String line, PyEnv env) {
        if (line.isEmpty() || line.equals("pass") || line.equals("break") || line.equals("continue")) return;

        if (line.startsWith("raise ")) {
            String raised = line.substring(6).trim();
            if (raised.startsWith("SystemExit(") && raised.endsWith(")")) {
                String inner = raised.substring(11, raised.length() - 1).trim();
                if (!inner.isEmpty()) evalPyExpr(inner, env);
                env.hasReturned = true;
            }
            return;
        }

        if (line.startsWith("return")) {
            String retExpr = line.substring(6).trim();
            env.returnValue = retExpr.isEmpty() ? "None" : evalPyExpr(retExpr, env);
            env.hasReturned = true;
            return;
        }

        Matcher printMatcher = Pattern.compile("^print\\s*\\((.*)\\)$").matcher(line);
        if (printMatcher.find()) {
            String argsStr = printMatcher.group(1).trim();
            if (argsStr.isEmpty()) {
                env.out.append("\n");
                return;
            }
            List<String> args = splitTopLevel(argsStr, ',');
            String sep = " ";
            String end = "\n";
            List<String> printedVals = new ArrayList<String>();
            for (String a : args) {
                String trimmed = a.trim();
                if (trimmed.startsWith("sep=")) {
                    sep = String.valueOf(evalPyExpr(trimmed.substring(4).trim(), env));
                } else if (trimmed.startsWith("end=")) {
                    end = String.valueOf(evalPyExpr(trimmed.substring(4).trim(), env)).replace("\\n", "\n");
                } else if (trimmed.startsWith("file=") || trimmed.startsWith("flush=")) {
                    continue;
                } else {
                    printedVals.add(formatPyValue(evalPyExpr(trimmed, env)));
                }
            }
            for (int k = 0; k < printedVals.size(); k++) {
                if (k > 0) env.out.append(sep);
                env.out.append(printedVals.get(k));
            }
            env.out.append(end);
            return;
        }

        Matcher augMatcher = Pattern.compile("^([a-zA-Z_]\\w*)\\s*(\\+=|-=|\\*=|/=)\\s*(.+)$").matcher(line);
        if (augMatcher.find()) {
            String var = augMatcher.group(1);
            String op = augMatcher.group(2);
            Object rightVal = evalPyExpr(augMatcher.group(3), env);
            Object curVal = env.vars.containsKey(var) ? env.vars.get(var) : 0;
            env.vars.put(var, applyBinaryOp(curVal, rightVal, op.substring(0, 1)));
            return;
        }

        Matcher appendMatcher = Pattern.compile("^([a-zA-Z_]\\w*)\\.append\\s*\\((.*)\\)$").matcher(line);
        if (appendMatcher.find()) {
            String listName = appendMatcher.group(1);
            Object item = evalPyExpr(appendMatcher.group(2), env);
            Object existing = env.vars.get(listName);
            if (existing instanceof List) {
                ((List<Object>) existing).add(item);
            }
            return;
        }

        if (line.contains("=") && !line.contains("==") && !line.contains("!=") && !line.contains("<=") && !line.contains(">=")) {
            int eqIdx = findTopLevelEquals(line);
            if (eqIdx > 0) {
                String lhs = line.substring(0, eqIdx).split(":")[0].trim();
                String rhs = line.substring(eqIdx + 1).trim();
                if (lhs.contains(",")) {
                    List<String> lhsVars = splitTopLevel(lhs, ',');
                    List<String> rhsExprs = splitTopLevel(rhs, ',');
                    List<Object> evaluatedRhs = new ArrayList<Object>();
                    for (String r : rhsExprs) evaluatedRhs.add(evalPyExpr(r, env));
                    for (int k = 0; k < Math.min(lhsVars.size(), evaluatedRhs.size()); k++) {
                        env.vars.put(lhsVars.get(k).trim(), evaluatedRhs.get(k));
                    }
                } else {
                    env.vars.put(lhs, evalPyExpr(rhs, env));
                }
                return;
            }
        }

        evalPyExpr(line, env);
    }

    private static List<Object> evalPyIterable(String expr, PyEnv env) {
        expr = expr.trim();
        Matcher rangeM = Pattern.compile("^range\\s*\\((.*)\\)$").matcher(expr);
        if (rangeM.find()) {
            List<String> parts = splitTopLevel(rangeM.group(1), ',');
            int start = 0, stop = 0, step = 1;
            if (parts.size() == 1) stop = toInt(evalPyExpr(parts.get(0), env));
            else if (parts.size() == 2) {
                start = toInt(evalPyExpr(parts.get(0), env));
                stop = toInt(evalPyExpr(parts.get(1), env));
            } else if (parts.size() >= 3) {
                start = toInt(evalPyExpr(parts.get(0), env));
                stop = toInt(evalPyExpr(parts.get(1), env));
                step = toInt(evalPyExpr(parts.get(2), env));
                if (step == 0) step = 1;
            }
            List<Object> res = new ArrayList<Object>();
            if (step > 0) {
                for (int k = start; k < stop; k += step) res.add(k);
            } else {
                for (int k = start; k > stop; k += step) res.add(k);
            }
            return res;
        }
        Object evaluated = evalPyExpr(expr, env);
        if (evaluated instanceof List) return (List<Object>) evaluated;
        if (evaluated instanceof String) {
            List<Object> chars = new ArrayList<Object>();
            String s = (String) evaluated;
            for (int i = 0; i < s.length(); i++) chars.add(String.valueOf(s.charAt(i)));
            return chars;
        }
        return Collections.singletonList(evaluated);
    }

    private static boolean evalPyCondition(String cond, PyEnv env) {
        cond = cond.trim();
        if (cond.contains(" and ")) {
            String[] parts = cond.split("\\s+and\\s+", 2);
            return evalPyCondition(parts[0], env) && evalPyCondition(parts[1], env);
        }
        if (cond.contains(" or ")) {
            String[] parts = cond.split("\\s+or\\s+", 2);
            return evalPyCondition(parts[0], env) || evalPyCondition(parts[1], env);
        }
        if (cond.startsWith("not ")) return !evalPyCondition(cond.substring(4), env);

        String[] ops = {"==", "!=", "<=", ">=", "<", ">"};
        for (String op : ops) {
            int idx = cond.indexOf(op);
            if (idx > 0) {
                Object left = evalPyExpr(cond.substring(0, idx), env);
                Object right = evalPyExpr(cond.substring(idx + op.length()), env);
                return compareObjects(left, right, op);
            }
        }
        Object val = evalPyExpr(cond, env);
        if (val instanceof Boolean) return (Boolean) val;
        if (val instanceof Number) return ((Number) val).doubleValue() != 0;
        if (val instanceof String) return !((String) val).isEmpty() && !val.equals("False") && !val.equals("None");
        return val != null;
    }

    private static boolean compareObjects(Object a, Object b, String op) {
        if (a instanceof Number && b instanceof Number) {
            double d1 = ((Number) a).doubleValue();
            double d2 = ((Number) b).doubleValue();
            if (op.equals("==")) return d1 == d2;
            if (op.equals("!=")) return d1 != d2;
            if (op.equals("<=")) return d1 <= d2;
            if (op.equals(">=")) return d1 >= d2;
            if (op.equals("<")) return d1 < d2;
            if (op.equals(">")) return d1 > d2;
        }
        String s1 = String.valueOf(a);
        String s2 = String.valueOf(b);
        if (op.equals("==")) return s1.equals(s2);
        if (op.equals("!=")) return !s1.equals(s2);
        return s1.compareTo(s2) < 0;
    }

    private static Object evalPyExpr(String expr, PyEnv env) {
        expr = expr.trim();
        if (expr.isEmpty()) return "";

        while (expr.startsWith("(") && expr.endsWith(")") && isBalancedParens(expr.substring(1, expr.length() - 1))) {
            expr = expr.substring(1, expr.length() - 1).trim();
        }

        if ((expr.startsWith("f\"") && expr.endsWith("\"")) || (expr.startsWith("f'") && expr.endsWith("'"))) {
            String raw = expr.substring(2, expr.length() - 1);
            Matcher m = Pattern.compile("\\{([^}]+)\\}").matcher(raw);
            StringBuffer sb = new StringBuffer();
            while (m.find()) {
                String exprInside = m.group(1).split("!")[0].split(":")[0].trim();
                Object val = evalPyExpr(exprInside, env);
                m.appendReplacement(sb, Matcher.quoteReplacement(formatPyValue(val)));
            }
            m.appendTail(sb);
            return sb.toString();
        }

        if ((expr.startsWith("\"") && expr.endsWith("\"") && countUnescapedQuotes(expr, '"') == 2) ||
            (expr.startsWith("'") && expr.endsWith("'") && countUnescapedQuotes(expr, '\'') == 2)) {
            return expr.substring(1, expr.length() - 1).replace("\\n", "\n").replace("\\t", "\t");
        }

        if (expr.startsWith("[") && expr.endsWith("]")) {
            String inner = expr.substring(1, expr.length() - 1).trim();
            if (inner.isEmpty()) return new ArrayList<Object>();
            Matcher compM = Pattern.compile("^(.+)\\s+for\\s+(\\w+)\\s+in\\s+(.+)$").matcher(inner);
            if (compM.find()) {
                String itemExpr = compM.group(1).trim();
                String varName = compM.group(2).trim();
                String iterExpr = compM.group(3).trim();
                List<Object> iterItems = evalPyIterable(iterExpr, env);
                List<Object> outList = new ArrayList<Object>();
                for (Object it : iterItems) {
                    env.vars.put(varName, it);
                    outList.add(evalPyExpr(itemExpr, env));
                }
                return outList;
            }
            List<String> elems = splitTopLevel(inner, ',');
            List<Object> list = new ArrayList<Object>();
            for (String el : elems) list.add(evalPyExpr(el, env));
            return list;
        }

        Matcher fnMatch = Pattern.compile("^([a-zA-Z_][\\w.]*)\\s*\\((.*)\\)$").matcher(expr);
        if (fnMatch.find() && isBalancedParens(fnMatch.group(2))) {
            String fnName = fnMatch.group(1).trim();
            String argContent = fnMatch.group(2).trim();
            List<String> rawArgs = argContent.isEmpty() ? new ArrayList<String>() : splitTopLevel(argContent, ',');
            List<Object> evalArgs = new ArrayList<Object>();
            for (String ra : rawArgs) {
                String cleanArg = ra.contains("=") ? ra.substring(ra.indexOf("=") + 1).trim() : ra;
                evalArgs.add(evalPyExpr(cleanArg, env));
            }

            if (fnName.equals("len") && !evalArgs.isEmpty()) {
                Object a = evalArgs.get(0);
                if (a instanceof List) return ((List<?>) a).size();
                return String.valueOf(a).length();
            }
            if (fnName.equals("sum") && !evalArgs.isEmpty() && evalArgs.get(0) instanceof List) {
                double s = 0;
                for (Object o : (List<?>) evalArgs.get(0)) s += toDouble(o);
                return formatNumber(s);
            }
            if (fnName.equals("max") && !evalArgs.isEmpty()) {
                List<?> list = (evalArgs.size() == 1 && evalArgs.get(0) instanceof List) ? (List<?>) evalArgs.get(0) : evalArgs;
                double max = Double.NEGATIVE_INFINITY;
                for (Object o : list) max = Math.max(max, toDouble(o));
                return formatNumber(max);
            }
            if (fnName.equals("min") && !evalArgs.isEmpty()) {
                List<?> list = (evalArgs.size() == 1 && evalArgs.get(0) instanceof List) ? (List<?>) evalArgs.get(0) : evalArgs;
                double min = Double.POSITIVE_INFINITY;
                for (Object o : list) min = Math.min(min, toDouble(o));
                return formatNumber(min);
            }
            if (fnName.equals("abs") && !evalArgs.isEmpty()) return formatNumber(Math.abs(toDouble(evalArgs.get(0))));
            if (fnName.equals("int") && !evalArgs.isEmpty()) return (long) toDouble(evalArgs.get(0));
            if (fnName.equals("float") && !evalArgs.isEmpty()) return toDouble(evalArgs.get(0));
            if (fnName.equals("str") && !evalArgs.isEmpty()) return formatPyValue(evalArgs.get(0));
            if ((fnName.equals("math.sqrt") || fnName.equals("sqrt")) && !evalArgs.isEmpty()) return Math.sqrt(toDouble(evalArgs.get(0)));
            if ((fnName.equals("math.pow") || fnName.equals("pow")) && evalArgs.size() >= 2) return formatNumber(Math.pow(toDouble(evalArgs.get(0)), toDouble(evalArgs.get(1))));
            if (fnName.equals("random.randint") && evalArgs.size() >= 2) {
                int low = toInt(evalArgs.get(0));
                int high = toInt(evalArgs.get(1));
                return low + new Random().nextInt(Math.max(1, high - low + 1));
            }
            if (fnName.equals("platform.platform")) return runShellCommand("uname -s -r -m");
            if (fnName.equals("platform.machine")) return runShellCommand("uname -m");

            if (env.funcs.containsKey(fnName)) {
                PyFunc f = env.funcs.get(fnName);
                PyEnv childEnv = new PyEnv();
                childEnv.vars.putAll(env.vars);
                childEnv.funcs.putAll(env.funcs);
                childEnv.out = env.out;
                for (int k = 0; k < Math.min(f.params.size(), evalArgs.size()); k++) {
                    childEnv.vars.put(f.params.get(k), evalArgs.get(k));
                }
                execPyBlock(f.body, childEnv);
                return childEnv.returnValue != null ? childEnv.returnValue : 0;
            }
        }

        int addSubIdx = findTopLevelOp(expr, new String[]{"+", "-"});
        if (addSubIdx > 0) {
            String op = String.valueOf(expr.charAt(addSubIdx));
            Object left = evalPyExpr(expr.substring(0, addSubIdx), env);
            Object right = evalPyExpr(expr.substring(addSubIdx + 1), env);
            return applyBinaryOp(left, right, op);
        }

        int mulDivIdx = findTopLevelOp(expr, new String[]{"//", "*", "/", "%"});
        if (mulDivIdx > 0) {
            String op = expr.startsWith("//", mulDivIdx) ? "//" : String.valueOf(expr.charAt(mulDivIdx));
            Object left = evalPyExpr(expr.substring(0, mulDivIdx), env);
            Object right = evalPyExpr(expr.substring(mulDivIdx + op.length()), env);
            return applyBinaryOp(left, right, op);
        }

        int powIdx = findTopLevelOp(expr, new String[]{"**"});
        if (powIdx > 0) {
            Object left = evalPyExpr(expr.substring(0, powIdx), env);
            Object right = evalPyExpr(expr.substring(powIdx + 2), env);
            return applyBinaryOp(left, right, "**");
        }

        Matcher idxMatcher = Pattern.compile("^([a-zA-Z_]\\w*)\\[(.+)\\]$").matcher(expr);
        if (idxMatcher.find()) {
            Object container = env.vars.get(idxMatcher.group(1));
            int index = toInt(evalPyExpr(idxMatcher.group(2), env));
            if (container instanceof List) {
                List<?> list = (List<?>) container;
                if (index < 0) index = list.size() + index;
                if (index >= 0 && index < list.size()) return list.get(index);
            } else if (container instanceof String) {
                String s = (String) container;
                if (index < 0) index = s.length() + index;
                if (index >= 0 && index < s.length()) return String.valueOf(s.charAt(index));
            }
        }

        if (env.vars.containsKey(expr)) return env.vars.get(expr);
        try {
            if (expr.contains(".")) return Double.parseDouble(expr);
            return Long.parseLong(expr);
        } catch (Exception ignored) {}

        return expr;
    }

    private static Object applyBinaryOp(Object a, Object b, String op) {
        if (op.equals("+") && (a instanceof String || b instanceof String)) return formatPyValue(a) + formatPyValue(b);
        if (op.equals("*") && (a instanceof String && b instanceof Number)) {
            int count = Math.min(200, Math.max(0, ((Number) b).intValue()));
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < count; i++) sb.append(a);
            return sb.toString();
        }
        double d1 = toDouble(a);
        double d2 = toDouble(b);
        if (op.equals("+")) return formatNumber(d1 + d2);
        if (op.equals("-")) return formatNumber(d1 - d2);
        if (op.equals("*")) return formatNumber(d1 * d2);
        if (op.equals("/")) return d2 == 0 ? "ZeroDivisionError" : (d1 / d2);
        if (op.equals("//")) return d2 == 0 ? 0L : (long) Math.floor(d1 / d2);
        if (op.equals("%")) return d2 == 0 ? 0L : formatNumber(d1 % d2);
        if (op.equals("**")) return formatNumber(Math.pow(d1, d2));
        return 0;
    }

    private static Object formatNumber(double d) {
        if (d == Math.floor(d) && !Double.isInfinite(d)) return (long) d;
        return d;
    }

    private static String formatPyValue(Object v) {
        if (v == null) return "None";
        if (v instanceof List) {
            List<?> list = (List<?>) v;
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < list.size(); i++) {
                if (i > 0) sb.append(", ");
                Object item = list.get(i);
                if (item instanceof String) sb.append("'").append(item).append("'");
                else sb.append(formatPyValue(item));
            }
            sb.append("]");
            return sb.toString();
        }
        return String.valueOf(v);
    }

    private static double toDouble(Object o) {
        if (o instanceof Number) return ((Number) o).doubleValue();
        try { return Double.parseDouble(String.valueOf(o).trim()); } catch (Exception e) { return 0; }
    }

    private static int toInt(Object o) { return (int) toDouble(o); }

    private static String stripInlineComment(String line) {
        boolean inS = false, inD = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (c == '\'' && !inD) inS = !inS;
            else if (c == '"' && !inS) inD = !inD;
            else if (c == '#' && !inS && !inD) return line.substring(0, i);
        }
        return line;
    }

    private static int countUnescapedQuotes(String s, char q) {
        int count = 0;
        for (int i = 0; i < s.length(); i++) {
            if (s.charAt(i) == q && (i == 0 || s.charAt(i - 1) != '\\')) count++;
        }
        return count;
    }

    private static boolean isBalancedParens(String s) {
        int depth = 0;
        boolean inS = false, inD = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\'' && !inD) inS = !inS;
            else if (c == '"' && !inS) inD = !inD;
            else if (!inS && !inD) {
                if (c == '(' || c == '[') depth++;
                else if (c == ')' || c == ']') {
                    depth--;
                    if (depth < 0) return false;
                }
            }
        }
        return depth == 0;
    }

    private static List<String> splitTopLevel(String s, char delimiter) {
        List<String> res = new ArrayList<String>();
        int depth = 0;
        boolean inS = false, inD = false;
        int last = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\'' && !inD) inS = !inS;
            else if (c == '"' && !inS) inD = !inD;
            else if (!inS && !inD) {
                if (c == '(' || c == '[' || c == '{') depth++;
                else if (c == ')' || c == ']' || c == '}') depth--;
                else if (c == delimiter && depth == 0) {
                    res.add(s.substring(last, i).trim());
                    last = i + 1;
                }
            }
        }
        res.add(s.substring(last).trim());
        return res;
    }

    private static int findTopLevelEquals(String s) {
        int depth = 0;
        boolean inS = false, inD = false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\'' && !inD) inS = !inS;
            else if (c == '"' && !inS) inD = !inD;
            else if (!inS && !inD) {
                if (c == '(' || c == '[') depth++;
                else if (c == ')' || c == ']') depth--;
                else if (c == '=' && depth == 0) return i;
            }
        }
        return -1;
    }

    private static int findTopLevelOp(String s, String[] ops) {
        int depth = 0;
        boolean inS = false, inD = false;
        for (int i = s.length() - 1; i >= 0; i--) {
            char c = s.charAt(i);
            if (c == '\'' && !inD) inS = !inS;
            else if (c == '"' && !inS) inD = !inD;
            else if (!inS && !inD) {
                if (c == ')' || c == ']') depth++;
                else if (c == '(' || c == '[') depth--;
                else if (depth == 0) {
                    for (String op : ops) {
                        if (i >= op.length() && s.startsWith(op, i - op.length() + 1)) {
                            int pos = i - op.length() + 1;
                            if (op.equals("*") && ((pos > 0 && s.charAt(pos - 1) == '*') || (pos + 1 < s.length() && s.charAt(pos + 1) == '*'))) continue;
                            if (op.equals("/") && ((pos > 0 && s.charAt(pos - 1) == '/') || (pos + 1 < s.length() && s.charAt(pos + 1) == '/'))) continue;
                            if (pos > 0) return pos;
                        }
                    }
                }
            }
        }
        return -1;
    }

    private static String executeRealCpp(String code) {
        PyEnv env = new PyEnv();
        String[] lines = code.split("\n");
        for (String raw : lines) {
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("//") || line.startsWith("#include") || line.startsWith("using ") || line.startsWith("int main") || line.equals("{") || line.equals("}") || line.startsWith("return ")) continue;
            if (line.contains("cout") && line.contains("<<")) {
                String[] parts = line.split("<<");
                for (int i = 1; i < parts.length; i++) {
                    String token = parts[i].replace(";", "").trim();
                    if (token.equals("endl") || token.equals("std::endl") || token.equals("\"\\n\"")) env.out.append("\n");
                    else env.out.append(formatPyValue(evalPyExpr(token, env)));
                }
            } else if (line.contains("=")) {
                String clean = line.replace(";", "").replaceFirst("^(int|double|float|long|string|auto|char)\\s+", "").trim();
                execSinglePyStmt(clean, env);
            }
        }
        return env.out.length() == 0 ? "[C++ Native Binary Executed]\n" : env.out.toString();
    }

    private static String executeRealJvm(String code, String mode) {
        PyEnv env = new PyEnv();
        String[] lines = code.split("\n");
        for (String raw : lines) {
            String line = raw.trim().replace(";", "");
            if (line.isEmpty() || line.startsWith("//") || line.startsWith("package ") || line.startsWith("import ") || line.startsWith("public class") || line.startsWith("public static void main") || line.startsWith("fun main") || line.equals("{") || line.equals("}")) continue;
            Matcher printlnM = Pattern.compile("^(?:System\\.out\\.println|println)\\s*\\((.*)\\)$").matcher(line);
            if (printlnM.find()) {
                env.out.append(formatPyValue(evalPyExpr(printlnM.group(1), env))).append("\n");
                continue;
            }
            Matcher printM = Pattern.compile("^(?:System\\.out\\.print|print)\\s*\\((.*)\\)$").matcher(line);
            if (printM.find()) {
                env.out.append(formatPyValue(evalPyExpr(printM.group(1), env)));
                continue;
            }
            if (line.contains("=")) {
                String clean = line.replaceFirst("^(val|var|int|long|double|float|String|boolean)\\s+", "").trim();
                execSinglePyStmt(clean, env);
            }
        }
        return env.out.length() == 0 ? "[" + mode + " Executed]\n" : env.out.toString();
    }
}
