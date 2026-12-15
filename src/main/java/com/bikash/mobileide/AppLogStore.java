package com.bikash.mobileide;

import android.content.Context;
import android.os.Process;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

/** Bounded, app-private event and crash log. This is not a system-wide Logcat reader. */
public final class AppLogStore {
    private static final long MAX_FILE_BYTES = 256L * 1024L;
    private static final long MAX_READ_BYTES = 128L * 1024L;
    private static final AtomicBoolean CRASH_HANDLER_INSTALLED = new AtomicBoolean(false);

    private AppLogStore() {}

    public static void installCrashHandler(final Context context) {
        if (context == null || !CRASH_HANDLER_INSTALLED.compareAndSet(false, true)) return;
        final Context app = context.getApplicationContext();
        final Thread.UncaughtExceptionHandler previous = Thread.getDefaultUncaughtExceptionHandler();
        Thread.setDefaultUncaughtExceptionHandler(new Thread.UncaughtExceptionHandler() {
            @Override public void uncaughtException(Thread thread, Throwable error) {
                StringWriter stack = new StringWriter();
                if (error != null) error.printStackTrace(new PrintWriter(stack));
                append(app, "FATAL", "CrashHandler",
                    "Uncaught exception on thread " + (thread == null ? "unknown" : thread.getName())
                        + "\n" + stack.toString());
                if (previous != null) {
                    previous.uncaughtException(thread, error);
                } else {
                    Process.killProcess(Process.myPid());
                    System.exit(10);
                }
            }
        });
        append(app, "INFO", "AppLogStore", "App crash diagnostics initialized.");
    }

    public static synchronized void append(Context context, String level, String tag, String message) {
        if (context == null) return;
        try {
            File directory = new File(context.getFilesDir(), "diagnostics");
            if (!directory.isDirectory() && !directory.mkdirs() && !directory.isDirectory()) return;
            File file = new File(directory, "oxdroid-app.log");
            if (file.length() > MAX_FILE_BYTES) {
                File previous = new File(directory, "oxdroid-app.log.1");
                if (previous.exists()) previous.delete();
                if (!file.renameTo(previous)) file.delete();
            }

            String stamp = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US).format(new Date());
            String line = stamp + " [" + safe(level) + "] " + safe(tag) + "  "
                + safe(message) + "\n";
            byte[] bytes = line.getBytes(StandardCharsets.UTF_8);
            try (FileOutputStream output = new FileOutputStream(file, true)) {
                output.write(bytes);
                output.flush();
            }
        } catch (Exception ignored) {
            // Diagnostics must never crash or block the application workflow.
        }
    }

    public static synchronized String readTail(Context context) {
        if (context == null) return "No application context is available.";
        File directory = new File(context.getFilesDir(), "diagnostics");
        File file = new File(directory, "oxdroid-app.log");
        if (!file.isFile()) return "No application diagnostics have been recorded yet.";
        try (FileInputStream input = new FileInputStream(file);
             ByteArrayOutputStream output = new ByteArrayOutputStream()) {
            long skip = Math.max(0L, file.length() - MAX_READ_BYTES);
            boolean omittedEarlierBytes = skip > 0;
            while (skip > 0) {
                long count = input.skip(skip);
                if (count <= 0) break;
                skip -= count;
            }
            byte[] buffer = new byte[4096];
            int count;
            while ((count = input.read(buffer)) != -1 && output.size() < MAX_READ_BYTES) {
                int accepted = (int) Math.min(count, MAX_READ_BYTES - output.size());
                output.write(buffer, 0, accepted);
            }
            String value = new String(output.toByteArray(), StandardCharsets.UTF_8);
            return omittedEarlierBytes ? "[Earlier log bytes omitted]\n" + value : value;
        } catch (Exception error) {
            return "Unable to read application diagnostics: " + error.getClass().getSimpleName();
        }
    }

    public static synchronized boolean clear(Context context) {
        if (context == null) return false;
        File directory = new File(context.getFilesDir(), "diagnostics");
        File current = new File(directory, "oxdroid-app.log");
        File previous = new File(directory, "oxdroid-app.log.1");
        boolean currentOk = !current.exists() || current.delete();
        boolean previousOk = !previous.exists() || previous.delete();
        return currentOk && previousOk;
    }

    private static String safe(String value) {
        if (value == null) return "";
        return value.replace("\r", " ").replace("\n", "\\n");
    }
}
