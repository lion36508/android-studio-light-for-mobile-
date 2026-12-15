package com.bikash.mobileide;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.DialogInterface;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Build;
import android.text.Editable;
import android.text.TextWatcher;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.animation.DecelerateInterpolator;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import android.util.Log;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import java.io.File;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

public class MainActivity extends Activity {

    private LinearLayout projectsContainer;
    private LinearLayout searchBarContainer;
    private EditText searchInput;
    private List<ProjectItem> projectList = new ArrayList<ProjectItem>();
    private SharedPreferences prefs;

    private static class ProjectItem {
        String name;
        String subtitle;
        String date;
        String icon;
        int badgeColor;
        String lang;
        String fileName;
        String starterCode;

        ProjectItem(String name, String subtitle, String date, String icon, int badgeColor, String lang, String fileName, String starterCode) {
            this.name = name;
            this.subtitle = subtitle;
            this.date = date;
            this.icon = icon;
            this.badgeColor = badgeColor;
            this.lang = lang;
            this.fileName = fileName;
            this.starterCode = starterCode;
        }
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        AppLogStore.installCrashHandler(getApplicationContext());
        AppLogStore.append(this, "INFO", "MainActivity", "Dashboard opened.");
        prefs = getSharedPreferences("oxdroid_prefs", MODE_PRIVATE);
        if (!loadProjectCatalog()) {
            projectList.clear();
            saveProjectCatalog();
        }
        setContentView(buildOriginalUI());
    }

    /**
     * Older builds seeded demo cards that looked like real projects even though
     * their source files were not generated. New installs start with a truthful,
     * empty catalog; users create or import actual workspace projects.
     */
    private void initDefaultProjects() {
        projectList.clear();
        saveProjectCatalog();
    }

    private boolean loadProjectCatalog() {
        String saved = prefs.getString("project_catalog", null);
        if (saved == null) return false;
        try {
            JSONArray catalog = new JSONArray(saved);
            projectList.clear();
            boolean removedStaleEntries = false;
            for (int i = 0; i < catalog.length(); i++) {
                JSONObject item = catalog.optJSONObject(i);
                if (item == null) continue;
                String name = item.optString("name", "").trim();
                String fileName = item.optString("fileName", "").trim();
                if (name.isEmpty() || fileName.isEmpty()) {
                    removedStaleEntries = true;
                    continue;
                }
                // Migrate legacy demo cards that pointed at files never written to disk.
                if (!EngineCore.workspaceEntryExists(this, fileName)) {
                    removedStaleEntries = true;
                    continue;
                }
                String savedLanguage = item.optString(
                    "lang", LanguageSupportRegistry.languageIdForFile(fileName)
                );
                String detectedLanguage = LanguageSupportRegistry.languageIdForFile(fileName);
                projectList.add(new ProjectItem(
                    name,
                    item.optString("subtitle", ""),
                    item.optString("date", ""),
                    item.optString("icon", "📁"),
                    item.optInt("badgeColor", Color.GRAY),
                    "text".equals(detectedLanguage) ? savedLanguage : detectedLanguage,
                    fileName,
                    item.optString("starterCode", "")
                ));
            }
            if (removedStaleEntries) saveProjectCatalog();
            return true;
        } catch (JSONException error) {
            Log.e("OxDroid", "Saved project catalog is invalid; restoring defaults", error);
            return false;
        }
    }

    private void saveProjectCatalog() {
        JSONArray catalog = new JSONArray();
        try {
            for (ProjectItem item : projectList) {
                JSONObject saved = new JSONObject();
                saved.put("name", item.name);
                saved.put("subtitle", item.subtitle);
                saved.put("date", item.date);
                saved.put("icon", item.icon);
                saved.put("badgeColor", item.badgeColor);
                saved.put("lang", item.lang);
                saved.put("fileName", item.fileName);
                saved.put("starterCode", item.starterCode);
                catalog.put(saved);
            }
            prefs.edit().putString("project_catalog", catalog.toString()).apply();
        } catch (JSONException error) {
            Log.e("OxDroid", "Unable to save project catalog", error);
        }
    }

    private View buildOriginalUI() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#08121F"));
        root.setLayoutParams(new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        // 1. TOP APP BAR (Hamburger, Title+Subtitle, Search, 3-Dots)
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(dp(16), dp(14), dp(16), dp(10));

        TextView menuBtn = new TextView(this);
        menuBtn.setText("≡");
        menuBtn.setTextColor(Color.WHITE);
        menuBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 27);
        menuBtn.setGravity(Gravity.CENTER);
        menuBtn.setContentDescription("Open navigation menu");
        menuBtn.setMinWidth(dp(48));
        menuBtn.setMinHeight(dp(48));
        menuBtn.setMinimumHeight(dp(48));
        menuBtn.setBackground(makeRoundedBg(Color.parseColor("#101E2E"), dp(12), Color.parseColor("#223A52")));
        addTouchEffect(menuBtn);
        menuBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                showDrawerMenu();
            }
        });
        topBar.addView(menuBtn);

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams titleLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        titleCol.setLayoutParams(titleLp);

        TextView titleTv = new TextView(this);
        titleTv.setText("OxDroid Studio");
        titleTv.setTextColor(Color.WHITE);
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19);
        titleTv.setTypeface(null, Typeface.BOLD);

        TextView subTitleTv = new TextView(this);
        subTitleTv.setText("ANDROID DEVELOPMENT WORKSPACE");
        subTitleTv.setTextColor(Color.parseColor("#8FA6BC"));
        subTitleTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);

        titleCol.addView(titleTv);
        titleCol.addView(subTitleTv);
        topBar.addView(titleCol);

        TextView searchBtn = new TextView(this);
        searchBtn.setText("⌕");
        searchBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 25);
        searchBtn.setGravity(Gravity.CENTER);
        searchBtn.setContentDescription("Search projects");
        searchBtn.setMinWidth(dp(48));
        searchBtn.setMinHeight(dp(48));
        searchBtn.setMinimumHeight(dp(48));
        searchBtn.setBackground(makeRoundedBg(Color.parseColor("#101E2E"), dp(12), Color.parseColor("#223A52")));
        addTouchEffect(searchBtn);
        searchBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if (searchBarContainer.getVisibility() == View.GONE) {
                    searchBarContainer.setVisibility(View.VISIBLE);
                    searchInput.requestFocus();
                } else {
                    searchInput.setText("");
                    searchBarContainer.setVisibility(View.GONE);
                }
            }
        });
        topBar.addView(searchBtn);

        TextView moreBtn = new TextView(this);
        moreBtn.setText("⋮");
        moreBtn.setTextColor(Color.parseColor("#D9E5F2"));
        moreBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 24);
        moreBtn.setGravity(Gravity.CENTER);
        moreBtn.setContentDescription("More options");
        moreBtn.setMinWidth(dp(48));
        moreBtn.setMinHeight(dp(48));
        moreBtn.setMinimumHeight(dp(48));
        moreBtn.setBackground(makeRoundedBg(Color.parseColor("#101E2E"), dp(12), Color.parseColor("#223A52")));
        addTouchEffect(moreBtn);
        moreBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                showTopMoreMenu();
            }
        });
        topBar.addView(moreBtn);

        root.addView(topBar);

        // COLLAPSIBLE LIVE SEARCH BAR
        searchBarContainer = new LinearLayout(this);
        searchBarContainer.setOrientation(LinearLayout.HORIZONTAL);
        searchBarContainer.setPadding(dp(16), dp(4), dp(16), dp(8));
        searchBarContainer.setVisibility(View.GONE);

        searchInput = new EditText(this);
        searchInput.setHint("Search projects by name or language...");
        searchInput.setHintTextColor(Color.parseColor("#7890A8"));
        searchInput.setTextColor(Color.WHITE);
        searchInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        searchInput.setPadding(dp(14), dp(10), dp(14), dp(10));
        searchInput.setBackground(makeRoundedBg(Color.parseColor("#101E2E"), dp(14), Color.parseColor("#29445E")));
        searchInput.setLayoutParams(new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        searchInput.addTextChangedListener(new TextWatcher() {
            @Override
            public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            @Override
            public void onTextChanged(CharSequence s, int start, int before, int count) {
                refreshProjectList(s.toString());
            }
            @Override
            public void afterTextChanged(Editable s) {}
        });
        searchBarContainer.addView(searchInput);
        root.addView(searchBarContainer);

        // MAIN SCROLLABLE BODY
        ScrollView scrollView = new ScrollView(this);
        LinearLayout.LayoutParams scrollLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f);
        scrollView.setLayoutParams(scrollLp);

        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(dp(16), dp(6), dp(16), dp(20));

        // 2. HERO BANNER — scalable vector art with accessible text overlay.
        FrameLayout bannerWrapper = new FrameLayout(this);
        bannerWrapper.setBackground(makeRoundedBg(Color.parseColor("#102238"), dp(18), Color.parseColor("#294D6D")));
        LinearLayout.LayoutParams bannerLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(158));
        bannerLp.setMargins(0, 0, 0, dp(18));
        bannerWrapper.setLayoutParams(bannerLp);

        ImageView bannerImg = new ImageView(this);
        bannerImg.setImageResource(R.drawable.oxdroid_hero_banner);
        bannerImg.setScaleType(ImageView.ScaleType.FIT_XY);
        bannerImg.setLayoutParams(new FrameLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        bannerWrapper.addView(bannerImg);

        LinearLayout bannerCopy = new LinearLayout(this);
        bannerCopy.setOrientation(LinearLayout.VERTICAL);
        bannerCopy.setGravity(Gravity.CENTER_VERTICAL);
        bannerCopy.setPadding(dp(18), 0, dp(8), 0);
        FrameLayout.LayoutParams bannerCopyLp = new FrameLayout.LayoutParams(
            dp(205), ViewGroup.LayoutParams.MATCH_PARENT, Gravity.START | Gravity.CENTER_VERTICAL);
        bannerCopy.setLayoutParams(bannerCopyLp);

        TextView bannerTitle = new TextView(this);
        bannerTitle.setText("Build with clarity.");
        bannerTitle.setTextColor(Color.parseColor("#F2F7FC"));
        bannerTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        bannerTitle.setTypeface(null, Typeface.BOLD);
        bannerTitle.setMaxLines(1);

        TextView bannerSubtitle = new TextView(this);
        bannerSubtitle.setText("Your mobile IDE for focused development.");
        bannerSubtitle.setTextColor(Color.parseColor("#B3C9DC"));
        bannerSubtitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        bannerSubtitle.setMaxLines(2);
        bannerSubtitle.setPadding(0, dp(5), 0, dp(7));

        TextView bannerAction = new TextView(this);
        bannerAction.setText("OPEN EDITOR  →");
        bannerAction.setTextColor(Color.parseColor("#73D8EA"));
        bannerAction.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        bannerAction.setTypeface(null, Typeface.BOLD);

        bannerCopy.addView(bannerTitle);
        bannerCopy.addView(bannerSubtitle);
        bannerCopy.addView(bannerAction);
        bannerWrapper.addView(bannerCopy);
        bannerWrapper.setContentDescription(projectList.isEmpty()
            ? "Create your first project in OxDroid Studio"
            : "Continue coding in " + projectList.get(0).name);
        addTouchEffect(bannerWrapper);
        bannerWrapper.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                openFirstProjectOrCreate();
            }
        });
        content.addView(bannerWrapper);
        animateContentIn(bannerWrapper, 20L);

        // 3. QUICK ACTIONS — TWO-COLUMN GRID FOR NARROW PHONE SCREENS
        LinearLayout actionsGrid = new LinearLayout(this);
        actionsGrid.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams actionsGridLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        actionsGridLp.setMargins(0, 0, 0, dp(14));
        actionsGrid.setLayoutParams(actionsGridLp);

        LinearLayout primaryActionsRow = new LinearLayout(this);
        primaryActionsRow.setOrientation(LinearLayout.HORIZONTAL);
        primaryActionsRow.addView(buildActionCard(
            "+", "New project", "Create a workspace",
            Color.parseColor("#173B63"), Color.parseColor("#8BC9FF"),
            new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    showNewProjectDialog();
                }
            }
        ));
        primaryActionsRow.addView(buildActionCard(
            "↗", "Open project", "Browse workspace",
            Color.parseColor("#173E43"), Color.parseColor("#7DDCCB"),
            new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    showOpenProjectDialog();
                }
            }
        ));
        actionsGrid.addView(primaryActionsRow);

        LinearLayout secondaryActionsRow = new LinearLayout(this);
        secondaryActionsRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams secondaryRowLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        secondaryRowLp.setMargins(0, dp(8), 0, 0);
        secondaryActionsRow.setLayoutParams(secondaryRowLp);
        secondaryActionsRow.addView(buildActionCard(
            "⇄", "Git", "Client not available yet",
            Color.parseColor("#30294D"), Color.parseColor("#C3B5FF"),
            new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    showCloneGitDialog();
                }
            }
        ));
        secondaryActionsRow.addView(buildActionCard(
            "▦", "Samples", "Starter templates",
            Color.parseColor("#244132"), Color.parseColor("#A6E4B8"),
            new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    showSamplesDialog();
                }
            }
        ));
        actionsGrid.addView(secondaryActionsRow);
        content.addView(actionsGrid);
        animateContentIn(actionsGrid, 75L);
        View buildStatusCard = buildBuildStatusCard();
        content.addView(buildStatusCard);
        animateContentIn(buildStatusCard, 120L);

        // 4. RECENT PROJECTS HEADER (Recent Projects + See All >)
        LinearLayout recentHeader = new LinearLayout(this);
        recentHeader.setOrientation(LinearLayout.HORIZONTAL);
        recentHeader.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams rhLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rhLp.setMargins(0, 0, 0, dp(12));
        recentHeader.setLayoutParams(rhLp);

        TextView recentTitle = new TextView(this);
        recentTitle.setText("Recent projects");
        recentTitle.setTextColor(Color.WHITE);
        recentTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        recentTitle.setTypeface(null, Typeface.BOLD);
        recentTitle.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        recentHeader.addView(recentTitle);

        TextView seeAllBtn = new TextView(this);
        seeAllBtn.setText("See all  →");
        seeAllBtn.setTextColor(Color.parseColor("#56C8E8"));
        seeAllBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        seeAllBtn.setTypeface(null, Typeface.BOLD);
        seeAllBtn.setGravity(Gravity.CENTER);
        seeAllBtn.setMinHeight(dp(48));
        seeAllBtn.setMinWidth(dp(72));
        seeAllBtn.setContentDescription("Search and view all workspace projects");
        addTouchEffect(seeAllBtn);
        seeAllBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                searchBarContainer.setVisibility(View.VISIBLE);
                searchInput.setText("");
                refreshProjectList("");
                Toast.makeText(MainActivity.this, "Showing projects and indexed workspace files", Toast.LENGTH_SHORT).show();
            }
        });
        recentHeader.addView(seeAllBtn);
        content.addView(recentHeader);

        // 5. RECENT PROJECTS DYNAMIC CONTAINER
        projectsContainer = new LinearLayout(this);
        projectsContainer.setOrientation(LinearLayout.VERTICAL);
        content.addView(projectsContainer);
        refreshProjectList("");

        scrollView.addView(content);
        root.addView(scrollView);

        // 6. BOTTOM NAVIGATION BAR (Home, Projects, Editor, Settings)
        LinearLayout bottomNav = new LinearLayout(this);
        bottomNav.setOrientation(LinearLayout.HORIZONTAL);
        bottomNav.setGravity(Gravity.CENTER);
        bottomNav.setBackgroundColor(Color.parseColor("#0B1726"));
        bottomNav.setPadding(0, dp(7), 0, dp(7));

        bottomNav.addView(buildNavTab("⌂", "Home", true, new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                searchBarContainer.setVisibility(View.GONE);
                refreshProjectList("");
                Toast.makeText(MainActivity.this, "🏠 OxDroid Home", Toast.LENGTH_SHORT).show();
            }
        }));
        bottomNav.addView(buildNavTab("▦", "Projects", false, new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                showOpenProjectDialog();
            }
        }));
        bottomNav.addView(buildNavTab("</>", "Editor", false, new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                openFirstProjectOrCreate();
            }
        }));
        bottomNav.addView(buildNavTab("⚙", "Settings", false, new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                showSettingsDialog();
            }
        }));

        root.addView(bottomNav);
        SystemBarInsets.apply(root);
        return root;
    }

    private View buildBuildStatusCard() {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(15), dp(14), dp(15), dp(13));
        card.setBackground(makeRoundedBg(
            Color.parseColor("#101E2E"), dp(15), Color.parseColor("#29445E")
        ));
        LinearLayout.LayoutParams cardLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT
        );
        cardLp.setMargins(dp(4), dp(2), dp(4), dp(20));
        card.setLayoutParams(cardLp);

        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);

        TextView title = new TextView(this);
        title.setText("Build environment");
        title.setTextColor(Color.parseColor("#EAF2FB"));
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        title.setTypeface(null, Typeface.BOLD);
        title.setLayoutParams(new LinearLayout.LayoutParams(
            0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f
        ));

        TextView state = new TextView(this);
        state.setText("NOT READY");
        state.setTextColor(Color.parseColor("#FF9A8E"));
        state.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        state.setTypeface(null, Typeface.BOLD);
        state.setPadding(dp(9), dp(5), dp(9), dp(5));
        state.setBackground(makeRoundedBg(
            Color.parseColor("#38242A"), dp(8), Color.parseColor("#70414A")
        ));
        header.addView(title);
        header.addView(state);
        card.addView(header);

        TextView detail = new TextView(this);
        detail.setText("On-device Android build tools are not available in this app package.");
        detail.setTextColor(Color.parseColor("#9CB0C4"));
        detail.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        detail.setPadding(0, dp(9), 0, dp(11));
        card.addView(detail);

        TextView inspect = new TextView(this);
        inspect.setText("VIEW TOOLCHAIN DETAILS  →");
        inspect.setTextColor(Color.parseColor("#56C8E8"));
        inspect.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);
        inspect.setTypeface(null, Typeface.BOLD);
        inspect.setGravity(Gravity.CENTER_VERTICAL);
        inspect.setMinHeight(dp(48));
        inspect.setContentDescription("View build toolchain details");
        inspect.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                new AlertDialog.Builder(MainActivity.this)
                    .setTitle("Build toolchain status")
                    .setMessage(EngineCore.buildToolStatus(MainActivity.this))
                    .setPositiveButton("Close", null)
                    .show();
            }
        });
        card.addView(inspect);
        return card;
    }

    private View buildActionCard(String icon, String title, String sub, int bgColor, int subColor, View.OnClickListener listener) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.HORIZONTAL);
        card.setGravity(Gravity.CENTER_VERTICAL);
        card.setPadding(dp(12), dp(12), dp(10), dp(12));
        card.setBackground(makeRoundedBg(
            Color.parseColor("#101E2E"), dp(15), Color.parseColor("#223A52")
        ));

        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(94), 1f);
        lp.setMargins(dp(4), 0, dp(4), 0);
        card.setLayoutParams(lp);
        card.setMinimumHeight(dp(88));

        TextView iconTv = new TextView(this);
        iconTv.setText(icon);
        iconTv.setTextColor(Color.WHITE);
        iconTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 21);
        iconTv.setTypeface(null, Typeface.BOLD);
        iconTv.setGravity(Gravity.CENTER);
        iconTv.setBackground(makeRoundedBg(bgColor, dp(12), bgColor));
        iconTv.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        LinearLayout.LayoutParams iconLp = new LinearLayout.LayoutParams(dp(42), dp(42));
        iconLp.setMargins(0, 0, dp(10), 0);
        iconTv.setLayoutParams(iconLp);

        LinearLayout infoCol = new LinearLayout(this);
        infoCol.setOrientation(LinearLayout.VERTICAL);
        infoCol.setGravity(Gravity.CENTER_VERTICAL);
        infoCol.setLayoutParams(new LinearLayout.LayoutParams(
            0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f
        ));

        TextView titleTv = new TextView(this);
        titleTv.setText(title);
        titleTv.setTextColor(Color.parseColor("#EDF4FC"));
        titleTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        titleTv.setTypeface(null, Typeface.BOLD);
        titleTv.setMaxLines(1);

        TextView subTv = new TextView(this);
        subTv.setText(sub);
        subTv.setTextColor(subColor);
        subTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        subTv.setMaxLines(2);
        subTv.setPadding(0, dp(3), 0, 0);

        infoCol.addView(titleTv);
        infoCol.addView(subTv);
        card.addView(iconTv);
        card.addView(infoCol);

        card.setContentDescription((title + ". " + sub).replace("\n", " "));
        card.setFocusable(true);
        addTouchEffect(card);
        card.setOnClickListener(listener);
        return card;
    }

    private void refreshProjectList(String query) {
        projectsContainer.removeAllViews();
        String q = query == null ? "" : query.trim().toLowerCase();

        // Re-index the private workspace after each refresh/search so files
        // created outside the dashboard are still discoverable.
        List<ProjectItem> visibleItems = new ArrayList<ProjectItem>(projectList);
        Set<String> indexedPaths = new HashSet<String>();
        for (ProjectItem item : projectList) indexedPaths.add(item.fileName);

        File workspaceRoot = EngineCore.getWorkspaceDir(this);
        List<String> workspaceFiles = new ArrayList<String>();
        collectWorkspaceSourceFiles(workspaceRoot, workspaceRoot, workspaceFiles, 0);
        for (String relativePath : workspaceFiles) {
            if (indexedPaths.contains(relativePath)) continue;
            String name = new File(relativePath).getName();
            visibleItems.add(new ProjectItem(
                name, "Workspace file • " + relativePath, "On disk", "▤",
                Color.parseColor("#24506A"), languageForWorkspaceFile(name),
                relativePath, ""
            ));
        }

        int shown = 0;
        for (final ProjectItem item : visibleItems) {
            String searchable = (item.name + " " + item.subtitle + " " + item.fileName)
                .toLowerCase();
            if (!q.isEmpty() && !searchable.contains(q)) continue;

            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.HORIZONTAL);
            card.setGravity(Gravity.CENTER_VERTICAL);
            card.setPadding(dp(14), dp(14), dp(14), dp(14));
            card.setBackground(makeRoundedBg(Color.parseColor("#101E2E"), dp(15), Color.parseColor("#223A52")));
            card.setContentDescription("Open project or workspace file " + item.name + ", " + item.subtitle + ", " + item.fileName);
            card.setMinimumHeight(dp(72));
            card.setFocusable(true);

            LinearLayout.LayoutParams cardLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            cardLp.setMargins(0, 0, 0, dp(12));
            card.setLayoutParams(cardLp);

            // Minimal project monogram avoids emoji-dependent icon rendering.
            TextView iconBox = new TextView(this);
            String projectMark = item.name == null || item.name.trim().isEmpty()
                ? "PR" : item.name.trim().substring(0, Math.min(2, item.name.trim().length())).toUpperCase();
            iconBox.setText(projectMark);
            iconBox.setTextColor(Color.WHITE);
            iconBox.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
            iconBox.setTypeface(null, Typeface.BOLD);
            iconBox.setGravity(Gravity.CENTER);
            iconBox.setBackground(makeRoundedBg(item.badgeColor, dp(12), item.badgeColor));
            LinearLayout.LayoutParams iconLp = new LinearLayout.LayoutParams(dp(48), dp(48));
            iconLp.setMargins(0, 0, dp(14), 0);
            iconBox.setLayoutParams(iconLp);
            card.addView(iconBox);

            LinearLayout infoCol = new LinearLayout(this);
            infoCol.setOrientation(LinearLayout.VERTICAL);
            infoCol.setLayoutParams(new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            TextView nameTv = new TextView(this);
            nameTv.setText(item.name);
            nameTv.setTextColor(Color.WHITE);
            nameTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
            nameTv.setTypeface(null, Typeface.BOLD);

            TextView subTv = new TextView(this);
            subTv.setText(item.subtitle);
            subTv.setTextColor(Color.parseColor("#91A8BE"));
            subTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            subTv.setPadding(0, dp(3), 0, 0);

            infoCol.addView(nameTv);
            infoCol.addView(subTv);
            card.addView(infoCol);

            LinearLayout rightCol = new LinearLayout(this);
            rightCol.setOrientation(LinearLayout.VERTICAL);
            rightCol.setGravity(Gravity.END);

            TextView menuDots = new TextView(this);
            menuDots.setText("⋯");
            menuDots.setTextColor(Color.parseColor("#8B949E"));
            menuDots.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
            menuDots.setGravity(Gravity.CENTER);
            menuDots.setMinWidth(dp(48));
            menuDots.setMinHeight(dp(48));
            menuDots.setMinimumHeight(dp(48));
            menuDots.setMinimumWidth(dp(48));
            menuDots.setContentDescription("More actions for " + item.name);
            menuDots.setFocusable(true);
            menuDots.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    showProjectItemMenu(item);
                }
            });

            TextView dateTv = new TextView(this);
            dateTv.setText(item.date);
            dateTv.setTextColor(Color.parseColor("#6E7681"));
            dateTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11);

            rightCol.addView(menuDots);
            rightCol.addView(dateTv);
            card.addView(rightCol);

            addTouchEffect(card);
            card.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    openEditorWithProject(item);
                }
            });

            projectsContainer.addView(card);
            animateContentIn(card, Math.min(shown, 4) * 35L);
            shown++;
        }

        if (shown == 0) {
            TextView empty = new TextView(this);
            empty.setText(q.isEmpty()
                ? "No projects yet. Create a project or open a starter from Samples."
                : "No projects or workspace files match \"" + query + "\".");
            empty.setTextColor(Color.parseColor("#91A8BE"));
            empty.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
            empty.setPadding(dp(16), dp(22), dp(16), dp(22));
            empty.setGravity(Gravity.CENTER);
            projectsContainer.addView(empty);
        }
    }

    private void collectWorkspaceSourceFiles(
        File root, File directory, List<String> files, int depth
    ) {
        if (depth > 24 || files.size() >= 200) return;
        File[] children = directory.listFiles();
        if (children == null) return;
        try {
            File canonicalRoot = root.getCanonicalFile();
            for (File child : children) {
                if (files.size() >= 200) return;
                String name = child.getName();
                if (name.startsWith(".") || "build".equals(name) ||
                    ".gradle".equals(name) || "out".equals(name)) continue;
                try {
                    File canonical = child.getCanonicalFile();
                    if (!canonical.getPath().startsWith(canonicalRoot.getPath() + File.separator)) continue;
                    if (!canonical.equals(child.getAbsoluteFile())) continue;
                    if (canonical.isDirectory()) {
                        collectWorkspaceSourceFiles(root, canonical, files, depth + 1);
                    } else if (canonical.isFile() && isWorkspaceSourceFile(name)) {
                        String relative = canonical.getPath().substring(canonicalRoot.getPath().length() + 1);
                        files.add(relative.replace(File.separatorChar, '/'));
                    }
                } catch (Exception ignored) {
                    // Skip unreadable and redirected paths; never expose them as source.
                }
            }
        } catch (Exception ignored) {
            // Fail closed when the private workspace root cannot be resolved.
        }
    }

    private boolean isWorkspaceSourceFile(String name) {
        return LanguageSupportRegistry.isEditableSource(name);
    }

    private String languageForWorkspaceFile(String fileName) {
        return LanguageSupportRegistry.languageIdForFile(fileName);
    }

    private View buildNavTab(String icon, String label, boolean active, View.OnClickListener listener) {
        LinearLayout tab = new LinearLayout(this);
        tab.setOrientation(LinearLayout.VERTICAL);
        tab.setGravity(Gravity.CENTER);
        tab.setMinimumHeight(dp(52));
        tab.setLayoutParams(new LinearLayout.LayoutParams(0, dp(58), 1f));

        int tint = active ? Color.parseColor("#56C8E8") : Color.parseColor("#8197AD");
        TextView iconTv = new TextView(this);
        iconTv.setText(icon);
        iconTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19);
        iconTv.setTypeface(null, Typeface.BOLD);
        iconTv.setTextColor(tint);
        iconTv.setGravity(Gravity.CENTER);
        iconTv.setMinHeight(dp(28));

        TextView labelTv = new TextView(this);
        labelTv.setText(label);
        labelTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10);
        labelTv.setTypeface(null, active ? Typeface.BOLD : Typeface.NORMAL);
        labelTv.setTextColor(tint);
        labelTv.setPadding(0, dp(2), 0, 0);
        labelTv.setGravity(Gravity.CENTER);
        labelTv.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);

        tab.addView(iconTv);
        tab.addView(labelTv);
        tab.setContentDescription(label);
        addTouchEffect(tab);
        tab.setOnClickListener(listener);
        return tab;
    }

    private void openEditorWithProject(ProjectItem item) {
        Intent intent = new Intent(this, EditorActivity.class);
        intent.putExtra("project_name", item.name);
        intent.putExtra("file_name", item.fileName);
        intent.putExtra("language", item.lang);
        intent.putExtra("starter_code", item.starterCode);
        AppLogStore.append(this, "INFO", "Workspace", "Opening " + item.fileName);
        startActivity(intent);
    }

    // DIALOG 1: NEW PROJECT CREATOR (Java, Kotlin, Python, C++)
    private void showNewProjectDialog() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(16), dp(20), dp(8));

        final EditText nameEt = new EditText(this);
        nameEt.setHint("Enter Project Name (e.g. SuperApp)");
        box.addView(nameEt);

        final String[] langs = {
            "☕ Android App (Java)",
            "▶ Video App Starter (Java)",
            "🐍 Python Source Project (editor only)",
            "⚡ Android NDK C++ (CMake)",
            "🟣 Kotlin + Jetpack Compose",
            "🟨 JavaScript Source Project (editor only)",
            "🔷 TypeScript Source Project (editor only)",
            "🎯 Dart Source Project (editor only)",
            "🐹 Go Source Project (editor only)",
            "🦀 Rust Source Project (editor only)",
            "🔹 C# Source Project (editor only)",
            "🌐 HTML Source Project (editor only)",
            "🎨 CSS Source Project (editor only)",
            "💎 Ruby Source Project (editor only)",
            "🐘 PHP Source Project (editor only)",
            "🗄️ SQL Source Project (editor only)",
            "⌨️ Shell Script Project (execution disabled)"
        };

        new AlertDialog.Builder(this)
            .setTitle("➕ Create New Project")
            .setView(box)
            .setItems(langs, new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    String rawName = nameEt.getText().toString().trim();
                    if (rawName.isEmpty()) rawName = "OxProject" + (projectList.size() + 1);
                    String nameError = ProjectName.validationError(rawName);
                    if (nameError != null) {
                        Toast.makeText(MainActivity.this, nameError, Toast.LENGTH_LONG).show();
                        return;
                    }
                    String fileStem = ProjectName.fileStem(rawName);

                    ProjectItem newItem;
                    if (which >= 5) {
                        String[] languageIds = {
                            "javascript", "typescript", "dart", "go", "rust", "csharp",
                            "html", "css", "ruby", "php", "sql", "shell"
                        };
                        String[] languageNames = {
                            "JavaScript", "TypeScript", "Dart", "Go", "Rust", "C#",
                            "HTML", "CSS", "Ruby", "PHP", "SQL", "Shell"
                        };
                        String[] languageIcons = {
                            "JS", "TS", "D", "Go", "Rs", "C#", "HTML", "CSS", "Rb", "PHP", "SQL", "$"
                        };
                        int languageIndex = which - 5;
                        if (languageIndex < 0 || languageIndex >= languageIds.length) return;
                        String generatedFile = ProjectScaffold.createSourceWorkspace(
                            MainActivity.this, rawName, languageIds[languageIndex]
                        );
                        if (generatedFile == null) {
                            Toast.makeText(MainActivity.this, "Could not create source workspace. Existing projects are never overwritten.", Toast.LENGTH_LONG).show();
                            return;
                        }
                        EngineCore.WorkspaceReadResult loaded = EngineCore.loadWorkspaceFile(
                            MainActivity.this, generatedFile, ""
                        );
                        if (!loaded.success) {
                            EngineCore.deleteWorkspaceTree(MainActivity.this, "projects/" + fileStem);
                            Toast.makeText(MainActivity.this, loaded.error, Toast.LENGTH_LONG).show();
                            return;
                        }
                        newItem = new ProjectItem(rawName,
                            languageNames[languageIndex] + " • Source Editing Only",
                            "Just now", languageIcons[languageIndex],
                            Color.parseColor("#64748B"), languageIds[languageIndex],
                            generatedFile, loaded.content);
                    } else if (which == 0) {
                        newItem = new ProjectItem(rawName, "Java • Android SDK", "Just now", "☕",
                            Color.parseColor("#00ACC1"), "java", fileStem + ".java",
                            "public class " + ProjectName.javaClassName(rawName) + " {\n    public static void main(String[] args) {\n        System.out.println(\"🚀 Welcome to " + ProjectName.javaStringContent(rawName) + " (Java)!\");\n    }\n}");
                    } else if (which == 1) {
                        newItem = new ProjectItem(rawName, "Video App • Android Java", "Just now", "▶",
                            Color.parseColor("#E53935"), "java", fileStem + ".java",
                            "// Video App Starter\n// Use the generated Android project tree and connect your authorized backend API.\n");
                    } else if (which == 2) {
                        newItem = new ProjectItem(rawName, "Python • Source Editing Only", "Just now", "🐍",
                            Color.parseColor("#D29922"), "python", fileStem + ".py",
                            "# " + rawName + " - Python 3\nname = \"" + ProjectName.pythonStringContent(rawName) + "\"\nprint('🐍 Running Python Project:', name)\nfor i in range(3):\n    print('Step:', i)");
                    } else if (which == 3) {
                        String packageFolder = fileStem.replace('-', '_');
                        newItem = new ProjectItem(rawName, "C++ • Android NDK / CMake", "Just now", "⚡",
                            Color.parseColor("#8957E5"), "cpp",
                            "projects/" + fileStem + "/app/src/main/cpp/native-lib.cpp",
                            "#include <jni.h>\\n#include <string>\\n\\n// Native Android library entry point.\\n");
                    } else {
                        String packageFolder = fileStem.replace('-', '_');
                        newItem = new ProjectItem(rawName, "Kotlin • Jetpack Compose", "Just now", "🟣",
                            Color.parseColor("#2EA043"), "kotlin",
                            "projects/" + fileStem + "/app/src/main/java/com/oxdroid/" + packageFolder + "/MainActivity.kt",
                            "package com.oxdroid." + packageFolder + "\\n\\nimport androidx.activity.ComponentActivity\\n");
                    }

                    if (which >= 0 && which <= 4) {
                        String generatedFile;
                        if (which == 2) {
                            generatedFile = ProjectScaffold.createPythonScript(MainActivity.this, rawName);
                        } else if (which == 3) {
                            generatedFile = ProjectScaffold.createCpp(MainActivity.this, rawName);
                        } else if (which == 4) {
                            generatedFile = ProjectScaffold.createKotlinCompose(MainActivity.this, rawName);
                        } else {
                            generatedFile = ProjectScaffold.create(MainActivity.this, rawName, which == 1);
                        }
                        if (generatedFile == null || generatedFile.trim().isEmpty()) {
                            Toast.makeText(MainActivity.this, "Project already exists or workspace storage could not save every file. No project was added.", Toast.LENGTH_LONG).show();
                            return;
                        }
                        newItem.fileName = generatedFile;
                        EngineCore.WorkspaceReadResult loaded = EngineCore.loadWorkspaceFile(
                            MainActivity.this, generatedFile, newItem.starterCode
                        );
                        if (!loaded.success) {
                            Toast.makeText(MainActivity.this, loaded.error, Toast.LENGTH_LONG).show();
                            return;
                        }
                        newItem.starterCode = loaded.content;
                    }
                    projectList.add(0, newItem);
                    saveProjectCatalog();
                    refreshProjectList("");
                    openEditorWithProject(newItem);
                }
            })
            .setNegativeButton("Cancel", null)
            .show();
    }

    // DIALOG 2: OPEN PROJECT / STORAGE EXPLORER
    private void showOpenProjectDialog() {
        if (projectList.isEmpty()) {
            try {
                if (!hasWorkspaceSourceFiles("", 0)) {
                    new AlertDialog.Builder(this)
                        .setTitle("Workspace is empty")
                        .setMessage("Create your first Android project, open a sample, or browse workspace folders.")
                        .setPositiveButton("Create project", new DialogInterface.OnClickListener() {
                            @Override public void onClick(DialogInterface dialog, int which) {
                                showNewProjectDialog();
                            }
                        })
                        .setNeutralButton("Browse folders", new DialogInterface.OnClickListener() {
                            @Override public void onClick(DialogInterface dialog, int which) {
                                showWorkspaceBrowser("");
                            }
                        })
                        .setNegativeButton("Samples", new DialogInterface.OnClickListener() {
                            @Override public void onClick(DialogInterface dialog, int which) {
                                showSamplesDialog();
                            }
                        })
                        .show();
                    return;
                }
            } catch (Exception error) {
                Toast.makeText(this, "Unable to inspect workspace: " + error.getMessage(), Toast.LENGTH_LONG).show();
            }
        }

        final List<String> labels = new ArrayList<String>();
        labels.add("Browse workspace folders…");
        for (ProjectItem item : projectList) {
            labels.add(item.icon + " " + item.name + "  —  " + item.fileName);
        }
        labels.add("＋ Create new project…");

        final String[] rows = labels.toArray(new String[0]);
        new AlertDialog.Builder(this)
            .setTitle("Open project")
            .setItems(rows, new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    if (which == 0) {
                        showWorkspaceBrowser("");
                    } else if (which == rows.length - 1) {
                        showNewProjectDialog();
                    } else if (which > 0 && which <= projectList.size()) {
                        openEditorWithProject(projectList.get(which - 1));
                    }
                }
            })
            .setNegativeButton("Close", null)
            .show();
    }

    /** Folder-first workspace browser with canonical-path and depth checks. */
    /** Checks the current workspace lazily; does not follow links or scan generated output. */
    private boolean hasWorkspaceSourceFiles(String relativeDirectory, int depth) throws java.io.IOException {
        if (depth > 24) return false;
        for (WorkspaceTree.Node node : WorkspaceTree.listChildren(this, relativeDirectory)) {
            if (!node.isDirectory()) return true;
            if (hasWorkspaceSourceFiles(node.relativePath, depth + 1)) return true;
        }
        return false;
    }

    /** Folder-first browser backed by the shared, bounded workspace tree model. */
    private void showWorkspaceBrowser(final String relativeDirectory) {
        final List<WorkspaceTree.Node> nodes;
        try {
            nodes = WorkspaceTree.listChildren(this, relativeDirectory);
        } catch (Exception error) {
            Toast.makeText(this, "Unable to browse workspace: " + error.getMessage(), Toast.LENGTH_LONG).show();
            return;
        }

        final List<String> paths = new ArrayList<String>();
        final List<Boolean> directories = new ArrayList<Boolean>();
        List<String> labels = new ArrayList<String>();
        if (relativeDirectory != null && !relativeDirectory.isEmpty()) {
            labels.add("←  ..");
            paths.add("..");
            directories.add(true);
        }
        for (WorkspaceTree.Node node : nodes) {
            labels.add(node.isDirectory() ? "📁  " + node.name + "/" : "📄  " + node.name);
            paths.add(node.relativePath);
            directories.add(node.isDirectory());
        }

        if (labels.isEmpty()) {
            Toast.makeText(this, "This folder contains no source files or subfolders.", Toast.LENGTH_SHORT).show();
            return;
        }

        final String[] rows = labels.toArray(new String[0]);
        new AlertDialog.Builder(this)
            .setTitle(relativeDirectory == null || relativeDirectory.isEmpty()
                ? "Workspace"
                : new File(relativeDirectory).getName())
            .setItems(rows, new DialogInterface.OnClickListener() {
                @Override public void onClick(DialogInterface dialog, int which) {
                    if (which < 0 || which >= paths.size()) return;
                    String selected = paths.get(which);
                    if (directories.get(which)) {
                        if ("..".equals(selected)) {
                            int slash = relativeDirectory.lastIndexOf('/');
                            showWorkspaceBrowser(slash < 0 ? "" : relativeDirectory.substring(0, slash));
                        } else {
                            showWorkspaceBrowser(selected);
                        }
                    } else {
                        openEditorWithProject(new ProjectItem(
                            new File(selected).getName(),
                            "Workspace file • " + selected,
                            "On disk", "▤", Color.parseColor("#24506A"),
                            languageForWorkspaceFile(selected), selected, ""
                        ));
                    }
                }
            })
            .setNegativeButton("Close", null)
            .show();
    }

    // DIALOG 3: GIT CLONE (not implemented yet; never report a fake clone)
    private void showCloneGitDialog() {
        new AlertDialog.Builder(this)
            .setTitle("Git Clone Not Available Yet")
            .setMessage("This version does not include a Git transport/client or credential handling. No repository has been downloaded and no files have been created. Git clone will be enabled after a real client is integrated and tested.")
            .setPositiveButton("OK", null)
            .show();
    }

    // DIALOG 4: SAMPLES & TEMPLATES
    private void showSamplesDialog() {
        final String[] samples = {
            "🐍 Python: Smart Calculator & Loop Engine",
            "⚡ C++: High-Speed Matrix Benchmark",
            "🟣 Kotlin: Android Compose Counter App",
            "☕ Java: Android SDK Toast & Lifecycle Demo",
            "🖥️ Linux Shell: Android CPU & RAM Inspector"
        };

        new AlertDialog.Builder(this)
            .setTitle("🎛️ Built-in Sample Templates")
            .setItems(samples, new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    ProjectItem sample;
                    if (which == 0) {
                        sample = new ProjectItem("PyCalculator", "Python 3 • Sample", "Template", "🐍",
                            Color.parseColor("#D29922"), "python", "sample_calc.py",
                            "# Python Smart Calculator Sample\na = 120\nb = 45\ntotal = a + b\nmult = a * 2\nprint('🐍 Python Native Calculator')\nprint('Addition (120 + 45):', total)\nprint('Multiply (120 * 2):', mult)\nfor i in range(4):\n    print('Iteration count:', i)");
                    } else if (which == 1) {
                        sample = new ProjectItem("CppBenchmark", "C++ • Source sample", "Template", "⚡",
                            Color.parseColor("#8957E5"), "cpp", "benchmark.cpp",
                            "#include <iostream>\nusing namespace std;\n\nint main() {\n    int cores = 8;\n    int score = cores * 950;\n    cout << \"⚡ ARM64 C++ Benchmark Started\" << endl;\n    cout << \"🏆 Multi-Core Score: \" << score << \" pts\" << endl;\n    return 0;\n}");
                    } else if (which == 2) {
                        sample = new ProjectItem("ComposeCounter", "Kotlin • Sample", "Template", "🟣",
                            Color.parseColor("#2EA043"), "kotlin", "Counter.kt",
                            "fun main() {\n    var count = 10\n    println(\"🟣 Jetpack Compose State Demo\")\n    println(\"Initial Counter Value: \" + count)\n}");
                    } else if (which == 3) {
                        sample = new ProjectItem("AndroidSDKDemo", "Java • Sample", "Template", "☕",
                            Color.parseColor("#00ACC1"), "java", "SdkDemo.java",
                            "public class SdkDemo {\n    public static void main(String[] args) {\n        System.out.println(\"☕ Android SDK Lifecycle Initialized\");\n        System.out.println(\"✅ Activity onCreate() -> onResume() Complete!\");\n    }\n}");
                    } else {
                        sample = new ProjectItem("SystemInspector", "Shell • Linux", "Template", "🖥️",
                            Color.parseColor("#196C3E"), "shell", "sysinfo.sh",
                            "echo '=== OxDroid Linux Kernel Info ==='\nuname -a\necho '=== Android Architecture ==='\ngetprop ro.product.cpu.abi\necho '=== Memory Status ==='\nfree -m 2>/dev/null || cat /proc/meminfo | head -n 5");
                    }
                    openEditorWithProject(sample);
                }
            })
            .setNegativeButton("Close", null)
            .show();
    }

    // PROJECT 3-DOTS CONTEXT MENU
    private void showProjectItemMenu(final ProjectItem item) {
        if (!projectList.contains(item)) {
            new AlertDialog.Builder(this)
                .setTitle(item.name)
                .setMessage(item.fileName)
                .setPositiveButton("Open in Code Editor", new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        openEditorWithProject(item);
                    }
                })
                .setNegativeButton("Close", null)
                .show();
            return;
        }

        String[] options = {
            "Open in Code Editor",
            "Check runtime availability (source is not executed)",
            "Remove from Dashboard",
            "Delete workspace files…"
        };
        new AlertDialog.Builder(this)
            .setTitle(item.icon + " " + item.name)
            .setItems(options, new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    if (which == 0) {
                        openEditorWithProject(item);
                    } else if (which == 1) {
                        EngineCore.ExecutionResult executionResult = EngineCore.executeCodeResult(
                            MainActivity.this, item.lang, item.fileName, item.starterCode
                        );
                        new AlertDialog.Builder(MainActivity.this)
                            .setTitle("Runtime availability")
                            .setMessage(executionResult.toDisplayText())
                            .setPositiveButton("Open Editor", new DialogInterface.OnClickListener() {
                                @Override public void onClick(DialogInterface d, int w) {
                                    openEditorWithProject(item);
                                }
                            })
                            .setNegativeButton("Close", null)
                            .show();
                    } else if (which == 2) {
                        projectList.remove(item);
                        saveProjectCatalog();
                        refreshProjectList(searchInput == null ? "" : searchInput.getText().toString());
                        Toast.makeText(MainActivity.this,
                            "Removed from Dashboard. Workspace files were kept.",
                            Toast.LENGTH_LONG).show();
                    } else if (which == 3) {
                        String deleteTarget = item.fileName;
                        String[] pathParts = item.fileName.replace('\\', '/').split("/");
                        if (pathParts.length >= 3 && "projects".equals(pathParts[0])) {
                            deleteTarget = "projects/" + pathParts[1];
                        }
                        final String target = deleteTarget;
                        new AlertDialog.Builder(MainActivity.this)
                            .setTitle("Delete workspace data?")
                            .setMessage("This permanently deletes " + target
                                + " from the private workspace. This cannot be undone.")
                            .setNegativeButton("Cancel", null)
                            .setPositiveButton("Delete", new DialogInterface.OnClickListener() {
                                @Override public void onClick(DialogInterface d, int w) {
                                    if (!EngineCore.deleteWorkspaceTree(MainActivity.this, target)) {
                                        Toast.makeText(MainActivity.this,
                                            "Delete failed. No success was reported.",
                                            Toast.LENGTH_LONG).show();
                                        return;
                                    }
                                    projectList.remove(item);
                                    saveProjectCatalog();
                                    refreshProjectList(searchInput == null ? "" : searchInput.getText().toString());
                                    Toast.makeText(MainActivity.this,
                                        "Deleted " + target, Toast.LENGTH_LONG).show();
                                }
                            })
                            .show();
                    }
                }
            })
            .show();
    }

    // DRAWER MENU (HAMBURGER ☰)
    private void showDrawerMenu() {
        String[] items = {
            "🧰 Runtime & Build Toolchain Status",
            "📝 Open Shell Script Editor (execution disabled)",
            "🛡️ Ironclad Open-Source Guarantee",
            "⚙️ IDE Settings & Preferences"
        };
        showMasterNeonDialog(items, "ui/green_neon.png", true, new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    if (which == 0) {
                        String abi = (Build.SUPPORTED_ABIS != null && Build.SUPPORTED_ABIS.length > 0) ? Build.SUPPORTED_ABIS[0] : Build.CPU_ABI;
                        new AlertDialog.Builder(MainActivity.this)
                            .setTitle("Runtime & Build Toolchain Status")
                            .setMessage("CPU Architecture: " + abi + "\n\n" +
                                "On-device Android APK build: NOT AVAILABLE yet.\n" +
                                "Python/C++/Java/Kotlin fallback: limited evaluator, not a full language compiler/runtime.\n" +
                                "Python/C++ daemon: used only if a real local service responds.\n" +
                                "Shell: Android /system/bin/sh is available.")
                            .setPositiveButton("Awesome", null)
                            .show();
                    } else if (which == 1) {
                        ProjectItem term = new ProjectItem("ShellScript", "Shell • Source editor", "Workspace", "⌘",
                            Color.parseColor("#196C3E"), "shell", "shell-script.sh",
                            "echo '=== OxDroid Shell Script Workspace ==='\necho 'Source editing is available; command execution is disabled until an isolated sandbox is verified.'");
                        openEditorWithProject(term);
                    } else if (which == 2) {
                        new AlertDialog.Builder(MainActivity.this)
                            .setTitle("🛡️ Ironclad Open-Source Promise")
                            .setMessage("OxDroid Studio belongs to students and developers worldwide.\n\n100% Free & Open Source Forever. It will NEVER be sold to any company.")
                            .setPositiveButton("OK", null)
                            .show();
                    } else {
                        showSettingsDialog();
                    }
                }
            });
    }

    // TOP RIGHT 3-DOTS MENU
    private void showTopMoreMenu() {
        String[] opts = {
            "🔄 Refresh Workspace",
            "🔍 Toggle Search Bar",
            "🧹 Clear Build Cache",
            "⚙️ Open Settings"
        };
        showMasterNeonDialog(opts, "ui/blue_neon.png", false, new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    if (which == 0) {
                        refreshProjectList("");
                        Toast.makeText(MainActivity.this, "✅ Workspace refreshed!", Toast.LENGTH_SHORT).show();
                    } else if (which == 1) {
                        searchBarContainer.setVisibility(
                            searchBarContainer.getVisibility() == View.VISIBLE ? View.GONE : View.VISIBLE);
                    } else if (which == 2) {
                        new AlertDialog.Builder(MainActivity.this)
                            .setTitle("Build Cache Not Connected")
                            .setMessage("The current app does not have an on-device build cache connected to this action. No files were deleted.")
                            .setPositiveButton("OK", null)
                            .show();
                    } else {
                        showSettingsDialog();
                    }
                }
            });
    }

    // SETTINGS DIALOG
    private void showSettingsDialog() {
        final int currentFont = prefs.getInt("font_size", 15);
        final boolean autoSave = prefs.getBoolean("auto_save", true);

        String[] settingsItems = {
            "🔤 Editor Font Size (Current: " + currentFont + "sp)",
            "💾 Auto-Save Code on Run (" + (autoSave ? "ON" : "OFF") + ")",
            "🧰 Check Android Build Toolchain Status",
            "📜 App crash logs and diagnostics",
            "🧹 Clear Recent Projects List"
        };

        showMasterNeonDialog(settingsItems, "ui/blue_neon.png", false, new DialogInterface.OnClickListener() {
                @Override
                public void onClick(DialogInterface dialog, int which) {
                    if (which == 0) {
                        int nextSize = (currentFont == 15) ? 18 : (currentFont == 18) ? 13 : 15;
                        prefs.edit().putInt("font_size", nextSize).apply();
                        Toast.makeText(MainActivity.this, "Font size set to " + nextSize + "sp", Toast.LENGTH_SHORT).show();
                    } else if (which == 1) {
                        prefs.edit().putBoolean("auto_save", !autoSave).apply();
                        Toast.makeText(MainActivity.this, "Auto-Save set to " + (!autoSave ? "ON" : "OFF"), Toast.LENGTH_SHORT).show();
                    } else if (which == 2) {
                        new AlertDialog.Builder(MainActivity.this)
                            .setTitle("Android Build Toolchain Status")
                            .setMessage(EngineCore.buildToolStatus(MainActivity.this))
                            .setPositiveButton("OK", null)
                            .show();
                    } else if (which == 3) {
                        startActivity(new Intent(MainActivity.this, AppDiagnosticsActivity.class));
                    } else if (which == 4) {
                        projectList.clear();
                        saveProjectCatalog();
                        refreshProjectList("");
                        Toast.makeText(MainActivity.this, "Recent project list cleared. Workspace files and Samples were kept.", Toast.LENGTH_LONG).show();
                    }
                }
            });
    }

    private GradientDrawable makeRoundedBg(int fillColor, int radiusPx, int strokeColor) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fillColor);
        gd.setCornerRadius(radiusPx);
        gd.setStroke(dp(1), strokeColor);
        return gd;
    }

    private void addTouchEffect(final View view) {
        view.setOnTouchListener(new View.OnTouchListener() {
            @Override
            public boolean onTouch(View v, MotionEvent event) {
                int action = event.getAction();
                if (action == MotionEvent.ACTION_DOWN) {
                    v.animate().cancel();
                    v.animate().alpha(0.84f).scaleX(0.985f).scaleY(0.985f)
                        .setDuration(90L)
                        .setInterpolator(new DecelerateInterpolator())
                        .start();
                } else if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
                    v.animate().cancel();
                    v.animate().alpha(1f).scaleX(1f).scaleY(1f)
                        .setDuration(170L)
                        .setInterpolator(new DecelerateInterpolator())
                        .start();
                }
                return false;
            }
        });
    }

    private void animateContentIn(View view, long delayMillis) {
        if (view == null) return;
        view.animate().cancel();
        view.setAlpha(0f);
        view.setTranslationY(dp(12));
        view.animate().alpha(1f).translationY(0f)
            .setStartDelay(delayMillis)
            .setDuration(280L)
            .setInterpolator(new DecelerateInterpolator())
            .start();
    }

    private void openFirstProjectOrCreate() {
        if (projectList.isEmpty()) {
            showNewProjectDialog();
            return;
        }
        openEditorWithProject(projectList.get(0));
    }

    private int dp(int val) {
        return (int) TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP, val, getResources().getDisplayMetrics());
    }

    private void showMasterNeonDialog(String[] items, String assetName, final boolean hasBuiltInText, final android.content.DialogInterface.OnClickListener listener) {
        try {
            final android.app.Dialog dialog = new android.app.Dialog(this);
            dialog.requestWindowFeature(android.view.Window.FEATURE_NO_TITLE);
            if (dialog.getWindow() != null) {
                dialog.getWindow().setBackgroundDrawable(new android.graphics.drawable.ColorDrawable(0));
            }

            android.widget.LinearLayout base = new android.widget.LinearLayout(this);
            base.setOrientation(android.widget.LinearLayout.VERTICAL);

            int imgW = 1536, imgH = 1024;
            try {
                java.io.InputStream is = getAssets().open(assetName);
                android.graphics.Bitmap bmp = android.graphics.BitmapFactory.decodeStream(is);
                is.close();
                if (bmp != null) {
                    imgW = bmp.getWidth();
                    imgH = bmp.getHeight();
                    base.setBackground(new android.graphics.drawable.BitmapDrawable(getResources(), bmp));
                }
            } catch (Exception e) {
                base.setBackgroundColor(android.graphics.Color.parseColor("#121829"));
            }

            int w = (int) (getResources().getDisplayMetrics().widthPixels * 0.96f);
            int h = (int) (w * ((float) imgH / (float) imgW));

            if (hasBuiltInText) {
                base.setWeightSum(5f);
                int padH = (int)(w * 0.08f);
                int padV = (int)(h * 0.09f);
                base.setPadding(padH, padV, padH, padV);

                android.view.View headerSlot = new android.view.View(this);
                headerSlot.setLayoutParams(new android.widget.LinearLayout.LayoutParams(
                    android.view.ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
                base.addView(headerSlot);

                for (int i = 0; i < items.length && i < 4; i++) {
                    final int idx = i;
                    android.view.View touchZone = new android.view.View(this);
                    touchZone.setLayoutParams(new android.widget.LinearLayout.LayoutParams(
                        android.view.ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
                    touchZone.setMinimumHeight(dp(48));
                    touchZone.setContentDescription(items[idx].replaceAll("^[^a-zA-Z0-9]+", "").trim());
                    touchZone.setFocusable(true);
                    touchZone.setOnClickListener(new android.view.View.OnClickListener() {
                        @Override
                        public void onClick(android.view.View v) {
                            try { dialog.dismiss(); } catch (Exception ignored) {}
                            if (listener != null) {
                                listener.onClick(dialog, idx);
                            }
                        }
                    });
                    base.addView(touchZone);
                }
            } else {
                base.setWeightSum(items.length);
                int padLeft = (int)(w * 0.22f);
                int padRight = (int)(w * 0.06f);
                int padTop = (int)(h * 0.065f);
                base.setPadding(padLeft, padTop, padRight, padTop);

                for (int i = 0; i < items.length; i++) {
                    final int idx = i;
                    android.widget.TextView tv = new android.widget.TextView(this);
                    String cleanText = items[i].replaceAll("^[^a-zA-Z0-9]+", "").trim();
                    tv.setText(cleanText);
                    tv.setTextColor(android.graphics.Color.WHITE);
                    tv.setTextSize(14.5f);
                    tv.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
                    tv.setGravity(android.view.Gravity.CENTER_VERTICAL);
                    tv.setLayoutParams(new android.widget.LinearLayout.LayoutParams(
                        android.view.ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
                    tv.setMinimumHeight(dp(48));
                    tv.setContentDescription(cleanText);
                    tv.setFocusable(true);

                    tv.setOnClickListener(new android.view.View.OnClickListener() {
                        @Override
                        public void onClick(android.view.View v) {
                            try { dialog.dismiss(); } catch (Exception ignored) {}
                            if (listener != null) {
                                listener.onClick(dialog, idx);
                            }
                        }
                    });
                    base.addView(tv);
                }
            }

            dialog.setContentView(base, new android.view.ViewGroup.LayoutParams(w, h));
            dialog.show();
            if (dialog.getWindow() != null) {
                dialog.getWindow().setLayout(w, h);
            }
        } catch (Exception ignored) {}
    }

}
