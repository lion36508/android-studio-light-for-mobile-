package com.bikash.mobileide;

import android.app.Activity;
import android.app.AlertDialog;
import android.graphics.Color;
import android.graphics.Typeface;
import android.os.Bundle;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.util.TypedValue;

/** Displays OxDroid's own bounded diagnostics, not privileged device Logcat. */
public class AppDiagnosticsActivity extends Activity {
    private TextView output;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0D1117"));

        LinearLayout header = new LinearLayout(this);
        header.setPadding(dp(16), dp(10), dp(16), dp(10));
        header.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = new TextView(this);
        title.setText("App Diagnostics");
        title.setTextColor(Color.WHITE);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        title.setTypeface(null, Typeface.BOLD);
        title.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        header.addView(title);

        Button refresh = new Button(this);
        refresh.setText("Refresh");
        refresh.setOnClickListener(v -> refreshLog());
        header.addView(refresh);
        Button clear = new Button(this);
        clear.setText("Clear");
        clear.setOnClickListener(v -> confirmClear());
        header.addView(clear);
        root.addView(header);

        TextView notice = new TextView(this);
        notice.setText("Local OxDroid events and uncaught crash traces only. Android system-wide Logcat access is not provided.");
        notice.setTextColor(Color.parseColor("#9AAFC4"));
        notice.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        notice.setPadding(dp(16), dp(4), dp(16), dp(12));
        root.addView(notice);

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        output = new TextView(this);
        output.setTypeface(Typeface.MONOSPACE);
        output.setTextColor(Color.parseColor("#D8E2EE"));
        output.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        output.setPadding(dp(14), dp(12), dp(14), dp(16));
        scroll.addView(output);
        root.addView(scroll, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        setContentView(root);
        refreshLog();
    }

    private void refreshLog() {
        if (output != null) output.setText(AppLogStore.readTail(this));
    }

    private void confirmClear() {
        new AlertDialog.Builder(this)
            .setTitle("Clear app diagnostics?")
            .setMessage("This removes the locally stored OxDroid event and crash log files.")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Clear", (dialog, which) -> {
                AppLogStore.clear(this);
                refreshLog();
            })
            .show();
    }

    private int dp(int value) {
        return (int) TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP, value, getResources().getDisplayMetrics());
    }
}
