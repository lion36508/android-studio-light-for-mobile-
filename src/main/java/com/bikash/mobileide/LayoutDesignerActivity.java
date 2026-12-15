package com.bikash.mobileide;

import android.app.Activity;
import android.content.ClipData;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.util.TypedValue;
import android.util.Xml;
import android.view.DragEvent;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import org.xmlpull.v1.XmlPullParser;

import java.io.StringReader;
import java.util.ArrayList;
import java.util.List;

/**
 * Lightweight visual editor for a safe subset of Android XML widgets.
 * It deliberately edits only the selected layout file and never compiles or runs a project.
 */
public class LayoutDesignerActivity extends Activity {
    private static final String ANDROID_NS = "http://schemas.android.com/apk/res/android";
    private String fileName;
    private LinearLayout previewColumn;
    private boolean canSaveLayout = true;
    private final List<View> components = new ArrayList<View>();

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        fileName = getIntent().getStringExtra("file_name");
        if (fileName == null || !fileName.toLowerCase().endsWith(".xml")) {
            Toast.makeText(this, "Design mode requires an Android XML layout file.", Toast.LENGTH_LONG).show();
            finish();
            return;
        }

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#F3F5F9"));

        LinearLayout toolbar = new LinearLayout(this);
        toolbar.setGravity(Gravity.CENTER_VERTICAL);
        toolbar.setPadding(dp(12), dp(8), dp(12), dp(8));
        toolbar.setBackgroundColor(Color.parseColor("#172333"));

        TextView back = toolbarButton("‹", "Back");
        back.setOnClickListener(v -> finish());
        toolbar.addView(back);

        TextView title = new TextView(this);
        title.setText("Layout Designer");
        title.setTextColor(Color.WHITE);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        title.setTypeface(null, Typeface.BOLD);
        title.setSingleLine(true);
        title.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        toolbar.addView(title);

        TextView save = toolbarButton("Save", "Save XML layout");
        save.setOnClickListener(v -> saveLayout());
        toolbar.addView(save);
        root.addView(toolbar);

        TextView section = new TextView(this);
        section.setText("COMPONENT PALETTE  ·  Tap to add, long-press to drag");
        section.setTextColor(Color.parseColor("#526174"));
        section.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        section.setTypeface(null, Typeface.BOLD);
        section.setPadding(dp(16), dp(12), dp(16), dp(5));
        root.addView(section);

        ScrollView paletteScroll = new ScrollView(this);
        paletteScroll.setFillViewport(false);
        LinearLayout palette = new LinearLayout(this);
        palette.setOrientation(LinearLayout.HORIZONTAL);
        palette.setPadding(dp(10), dp(3), dp(10), dp(8));
        addPaletteItem(palette, "TextView", "Text");
        addPaletteItem(palette, "Button", "Button");
        addPaletteItem(palette, "EditText", "Input");
        addPaletteItem(palette, "CheckBox", "Check");
        addPaletteItem(palette, "ImageView", "Image");
        paletteScroll.addView(palette);
        root.addView(paletteScroll);

        TextView previewTitle = new TextView(this);
        previewTitle.setText("DEVICE PREVIEW  ·  Drop components below");
        previewTitle.setTextColor(Color.parseColor("#526174"));
        previewTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        previewTitle.setTypeface(null, Typeface.BOLD);
        previewTitle.setPadding(dp(16), dp(8), dp(16), dp(8));
        root.addView(previewTitle);

        ScrollView previewScroll = new ScrollView(this);
        previewScroll.setFillViewport(true);
        previewScroll.setPadding(dp(14), dp(4), dp(14), dp(14));
        previewColumn = new LinearLayout(this);
        previewColumn.setOrientation(LinearLayout.VERTICAL);
        previewColumn.setPadding(dp(22), dp(26), dp(22), dp(26));
        previewColumn.setBackground(rounded(Color.WHITE, dp(18), Color.parseColor("#D4DCE7")));
        previewColumn.setMinimumHeight(dp(420));
        previewColumn.setOnDragListener(new View.OnDragListener() {
            @Override public boolean onDrag(View target, DragEvent event) {
                if (event.getAction() == DragEvent.ACTION_DRAG_STARTED) {
                    return event.getClipDescription() != null
                        && event.getClipDescription().hasMimeType("text/plain");
                }
                if (event.getAction() == DragEvent.ACTION_DROP) {
                    String type = event.getClipData().getItemAt(0).coerceToText(LayoutDesignerActivity.this).toString();
                    addComponent(type, null);
                    return true;
                }
                return event.getAction() == DragEvent.ACTION_DRAG_ENDED;
            }
        });
        previewScroll.addView(previewColumn, new ScrollView.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        root.addView(previewScroll, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        TextView hint = new TextView(this);
        hint.setText("Long-press a component to drag it. Long-press a placed item to remove it.");
        hint.setTextColor(Color.parseColor("#65758B"));
        hint.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        hint.setPadding(dp(14), dp(8), dp(14), dp(12));
        root.addView(hint);

        setContentView(root);
        loadExistingLayout();
    }

    private TextView toolbarButton(String text, String description) {
        TextView button = new TextView(this);
        button.setText(text);
        button.setTextColor(Color.WHITE);
        button.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        button.setGravity(Gravity.CENTER);
        button.setPadding(dp(12), dp(8), dp(12), dp(8));
        button.setMinimumHeight(dp(48));
        button.setContentDescription(description);
        return button;
    }

    private void addPaletteItem(LinearLayout palette, final String componentType, String label) {
        TextView chip = new TextView(this);
        chip.setText(label);
        chip.setTextColor(Color.parseColor("#DCE7F4"));
        chip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        chip.setGravity(Gravity.CENTER);
        chip.setPadding(dp(16), dp(9), dp(16), dp(9));
        chip.setBackground(rounded(Color.parseColor("#25384E"), dp(10), Color.parseColor("#405A76")));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, dp(44));
        lp.setMargins(dp(4), 0, dp(4), 0);
        chip.setLayoutParams(lp);
        chip.setOnClickListener(v -> addComponent(componentType, null));
        chip.setOnLongClickListener(v -> {
            ClipData data = ClipData.newPlainText("oxdroid-component", componentType);
            v.startDragAndDrop(data, new View.DragShadowBuilder(v), null, 0);
            return true;
        });
        palette.addView(chip);
    }

    private void addComponent(String type, String text) {
        View component;
        String label = text == null || text.trim().isEmpty() ? type : text;
        if ("Button".equals(type)) {
            Button button = new Button(this);
            button.setText(label);
            component = button;
        } else if ("EditText".equals(type)) {
            EditText input = new EditText(this);
            input.setSingleLine(true);
            input.setHint(label.equals("EditText") ? "Enter text" : label);
            component = input;
        } else if ("CheckBox".equals(type)) {
            android.widget.CheckBox check = new android.widget.CheckBox(this);
            check.setText(label);
            component = check;
        } else if ("ImageView".equals(type)) {
            TextView placeholder = new TextView(this);
            placeholder.setText("▧  Image placeholder");
            placeholder.setTextColor(Color.DKGRAY);
            placeholder.setGravity(Gravity.CENTER);
            placeholder.setMinHeight(dp(72));
            placeholder.setBackground(rounded(Color.parseColor("#E6EBF2"), dp(8), Color.LTGRAY));
            component = placeholder;
        } else {
            TextView textView = new TextView(this);
            textView.setText(label.equals("TextView") ? "TextView" : label);
            textView.setTextColor(Color.parseColor("#25364A"));
            textView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
            component = textView;
        }

        component.setTag(type);
        component.setPadding(dp(8), dp(8), dp(8), dp(8));
        component.setOnLongClickListener(v -> {
            previewColumn.removeView(v);
            components.remove(v);
            Toast.makeText(this, "Component removed from preview.", Toast.LENGTH_SHORT).show();
            return true;
        });
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(12);
        component.setLayoutParams(lp);
        previewColumn.addView(component);
        components.add(component);
    }

    private void loadExistingLayout() {
        EngineCore.WorkspaceReadResult result = EngineCore.loadWorkspaceFile(this, fileName, "");
        if (!result.success) {
            canSaveLayout = false;
            addComponent("TextView", "Unable to read source XML. No changes can be saved.");
            return;
        }
        if (result.content.trim().isEmpty()) {
            addComponent("TextView", "Your Android layout");
            return;
        }
        try {
            XmlPullParser parser = Xml.newPullParser();
            parser.setInput(new StringReader(result.content));
            int event;
            boolean foundRoot = false;
            while ((event = parser.next()) != XmlPullParser.END_DOCUMENT) {
                if (event != XmlPullParser.START_TAG) continue;
                String tag = parser.getName();
                int depth = parser.getDepth();
                if (depth == 1) {
                    foundRoot = true;
                    if (!"LinearLayout".equals(tag) || !hasOnlyAllowedAttributes(
                            parser, "orientation", "padding", "layout_width", "layout_height")) {
                        canSaveLayout = false;
                    }
                    continue;
                }
                if (depth != 2) {
                    canSaveLayout = false;
                    continue;
                }
                if (!("TextView".equals(tag) || "Button".equals(tag)
                        || "EditText".equals(tag) || "CheckBox".equals(tag)
                        || "ImageView".equals(tag))) {
                    canSaveLayout = false;
                    continue;
                }
                if (!hasOnlyAllowedAttributes(parser, "text", "hint",
                        "layout_width", "layout_height", "layout_marginBottom",
                        "textSize", "gravity")) {
                    canSaveLayout = false;
                }
                String text = parser.getAttributeValue(ANDROID_NS, "text");
                String hint = parser.getAttributeValue(ANDROID_NS, "hint");
                addComponent(tag, text == null ? hint : text);
            }
            if (!foundRoot) canSaveLayout = false;
            if (components.isEmpty()) addComponent("TextView", "Layout preview");
            if (!canSaveLayout) {
                Toast.makeText(this,
                    "This preview is read-only because the XML contains unsupported layout structure or attributes.",
                    Toast.LENGTH_LONG).show();
            }
        } catch (Exception error) {
            canSaveLayout = false;
            addComponent("TextView", "Preview is limited for this XML. Use Code View for this layout.");
            Toast.makeText(this, "XML parse failed. Source will be preserved unchanged.", Toast.LENGTH_LONG).show();
        }
    }

    private boolean hasOnlyAllowedAttributes(XmlPullParser parser, String... allowedNames) {
        for (int i = 0; i < parser.getAttributeCount(); i++) {
            if (!ANDROID_NS.equals(parser.getAttributeNamespace(i))) return false;
            String name = parser.getAttributeName(i);
            boolean allowed = false;
            for (String candidate : allowedNames) {
                if (candidate.equals(name)) { allowed = true; break; }
            }
            if (!allowed) return false;
        }
        return true;
    }

    private void saveLayout() {
        if (!canSaveLayout) {
            Toast.makeText(this,
                "Save blocked to protect unsupported XML. This designer only writes simple vertical LinearLayouts.",
                Toast.LENGTH_LONG).show();
            setResult(RESULT_CANCELED);
            return;
        }
        StringBuilder xml = new StringBuilder();
        xml.append("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n");
        xml.append("<LinearLayout xmlns:android=\"http://schemas.android.com/apk/res/android\" ");
        xml.append("android:orientation=\"vertical\" android:padding=\"24dp\" ");
        xml.append("android:layout_width=\"match_parent\" android:layout_height=\"match_parent\">\n");
        for (View component : components) {
            String type = component.getTag() == null ? "TextView" : component.getTag().toString();
            String text = "";
            if (component instanceof EditText) {
                text = ((EditText) component).getHint().toString();
            } else if (component instanceof TextView) {
                text = ((TextView) component).getText().toString();
            }
            if ("ImageView".equals(type)) {
                xml.append("  <TextView android:layout_width=\"match_parent\" android:layout_height=\"72dp\" ");
                xml.append("android:text=\"").append(escapeXml(text)).append("\" android:gravity=\"center\" />\n");
            } else {
                xml.append("  <").append(type).append(" android:layout_width=\"match_parent\" ");
                xml.append("android:layout_height=\"wrap_content\" android:layout_marginBottom=\"12dp\" ");
                if ("EditText".equals(type)) {
                    xml.append("android:hint=\"").append(escapeXml(text)).append("\" ");
                } else {
                    xml.append("android:text=\"").append(escapeXml(text)).append("\" ");
                }
                if ("TextView".equals(type)) xml.append("android:textSize=\"18sp\" ");
                xml.append("/>\n");
            }
        }
        xml.append("</LinearLayout>\n");

        if (!EngineCore.saveFile(this, fileName, xml.toString())) {
            Toast.makeText(this, "Unable to save layout XML.", Toast.LENGTH_LONG).show();
            setResult(RESULT_CANCELED);
            return;
        }
        setResult(RESULT_OK);
        Toast.makeText(this, "Saved " + fileName, Toast.LENGTH_SHORT).show();
        finish();
    }

    private static String escapeXml(String value) {
        if (value == null) return "";
        return value.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace("\"", "&quot;").replace("'", "&apos;");
    }

    private static GradientDrawable rounded(int color, int radius, int stroke) {
        GradientDrawable drawable = new GradientDrawable();
        drawable.setColor(color);
        drawable.setCornerRadius(radius);
        drawable.setStroke(1, stroke);
        return drawable;
    }

    private int dp(int value) {
        return (int) TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP, value, getResources().getDisplayMetrics());
    }
}
