package com.bikash.mobileide;

import android.content.Context;
import java.io.File;

/** Creates a real, portable Android project tree inside the IDE workspace. */
public final class ProjectScaffold {
    private ProjectScaffold() {}

    public static synchronized String create(Context context, String rawName, boolean videoTemplate) {
        if (ProjectName.validationError(rawName) != null) return null;

        String slug = ProjectName.fileStem(rawName);
        String packageName = "com.oxdroid." + slug.replace('-', '_');
        String root = "projects/" + slug + "/";
        String javaPath = root + "app/src/main/java/" + packageName.replace('.', '/') + "/MainActivity.java";

        // Never replace an existing project (including a partially-created one).
        if (EngineCore.workspaceEntryExists(context, root)) return null;

        String[][] generatedFiles = {
            {
                root + "settings.gradle",
                "pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }\n" +
                "dependencyResolutionManagement { repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS); repositories { google(); mavenCentral() } }\n" +
                "rootProject.name = '" + slug + "'\ninclude ':app'\n"
            },
            {
                root + "build.gradle",
                "plugins {\n" +
                "    id 'com.android.application' version '8.9.2' apply false\n" +
                "}\n"
            },
            {
                root + "gradle/wrapper/gradle-wrapper.properties",
                "distributionBase=GRADLE_USER_HOME\n" +
                "distributionPath=wrapper/dists\n" +
                "distributionUrl=https\\://services.gradle.org/distributions/gradle-8.11.1-bin.zip\n" +
                "networkTimeout=30000\nvalidateDistributionUrl=true\n" +
                "zipStoreBase=GRADLE_USER_HOME\nzipStorePath=wrapper/dists\n"
            },
            {
                root + ".gitignore",
                ".gradle/\nbuild/\n**/build/\nlocal.properties\n*.iml\n.idea/\n"
            },
            {
                root + "app/build.gradle",
                "plugins { id 'com.android.application' }\n\n" +
                "android { namespace '" + packageName + "'; compileSdk 36\n" +
                "    defaultConfig { applicationId '" + packageName + "'; minSdk 24; targetSdk 36; versionCode 1; versionName '1.0' }\n" +
                "}\n"
            },
            {
                root + "app/src/main/AndroidManifest.xml",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n" +
                "<manifest xmlns:android=\"http://schemas.android.com/apk/res/android\">\n" +
                "    <uses-permission android:name=\"android.permission.INTERNET\" />\n" +
                "    <application android:theme=\"@style/AppTheme\" android:label=\"" + escapeXml(rawName) + "\">\n" +
                "        <activity android:name=\".MainActivity\" android:exported=\"true\">\n" +
                "            <intent-filter><action android:name=\"android.intent.action.MAIN\" /><category android:name=\"android.intent.category.LAUNCHER\" /></intent-filter>\n" +
                "        </activity>\n" +
                "    </application>\n" +
                "</manifest>\n"
            },
            {
                root + "app/src/main/res/values/styles.xml",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<resources><style name=\"AppTheme\" parent=\"android:style/Theme.Material.Light.NoActionBar\"><item name=\"android:fontFamily\">sans</item><item name=\"android:colorAccent\">#3F51B5</item></style></resources>\n"
            },
            {
                root + "app/src/main/res/values/strings.xml",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<resources><string name=\"app_name\">" + escapeXml(rawName) + "</string></resources>\n"
            },
            {
                root + "app/src/main/res/layout/activity_main.xml",
                videoTemplate ? videoLayout() : basicLayout()
            },
            {
                javaPath,
                videoTemplate ? videoActivity(packageName) : basicActivity(packageName)
            }
        };

        try {
            for (String[] generatedFile : generatedFiles) {
                if (!EngineCore.saveFile(context, generatedFile[0], generatedFile[1])) {
                    EngineCore.deleteWorkspaceTree(context, root);
                    return null;
                }
            }
            String[][] wrapperAssets = {
                {"templates/gradle-wrapper/gradle-wrapper.jar", root + "gradle/wrapper/gradle-wrapper.jar"},
                {"templates/gradle-wrapper/gradlew", root + "gradlew"},
                {"templates/gradle-wrapper/gradlew.bat", root + "gradlew.bat"},
                {"templates/gradle-wrapper/NOTICE.txt", root + "gradle/wrapper/NOTICE.txt"}
            };
            for (String[] wrapper : wrapperAssets) {
                if (!EngineCore.copyBundledAsset(context, wrapper[0], wrapper[1])) {
                    EngineCore.deleteWorkspaceTree(context, root);
                    return null;
                }
            }
            File executableWrapper = new File(EngineCore.getWorkspaceDir(context), root + "gradlew");
            if (!executableWrapper.setExecutable(true, true)) {
                EngineCore.deleteWorkspaceTree(context, root);
                return null;
            }
            return javaPath;
        } catch (RuntimeException error) {
            EngineCore.deleteWorkspaceTree(context, root);
            return null;
        }
    }

    /** Creates a native C++ Android project using the NDK and CMake. */
    public static synchronized String createCpp(Context context, String rawName) {
        if (ProjectName.validationError(rawName) != null) return null;
        String slug = ProjectName.fileStem(rawName);
        String packageName = "com.oxdroid." + slug.replace('-', '_');
        String root = "projects/" + slug + "/";
        String mainPath = root + "app/src/main/cpp/native-lib.cpp";
        if (EngineCore.workspaceEntryExists(context, root)) return null;

        String generatedActivity =
            "package " + packageName + ";\n\n" +
            "import android.app.Activity;\nimport android.os.Bundle;\nimport android.widget.TextView;\n\n" +
            "public class MainActivity extends Activity {\n" +
            "    static { System.loadLibrary(\"oxdroid_native\"); }\n" +
            "    private static native String nativeGreeting();\n" +
            "    @Override protected void onCreate(Bundle state) {\n" +
            "        super.onCreate(state);\n" +
            "        TextView view = new TextView(this);\n" +
            "        view.setText(nativeGreeting());\n" +
            "        view.setTextSize(22);\n" +
            "        view.setPadding(32, 48, 32, 48);\n" +
            "        setContentView(view);\n" +
            "    }\n}\n";

        String generatedNative =
            "#include <jni.h>\n#include <string>\n\n" +
            "extern \"C\" JNIEXPORT jstring JNICALL\n" +
            "Java_" + packageName.replace("_", "_1").replace('.', '_') + "_MainActivity_nativeGreeting(\n" +
            "    JNIEnv* env, jclass /* type */) {\n" +
            "    const std::string message = \"OxDroid native C++ project is connected.\";\n" +
            "    return env->NewStringUTF(message.c_str());\n}\n";

        String[][] files = {
            {root + "settings.gradle",
                "pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }\n" +
                "dependencyResolutionManagement { repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS); repositories { google(); mavenCentral() } }\n" +
                "rootProject.name = '" + slug + "'\ninclude ':app'\n"},
            {root + "build.gradle",
                "plugins { id 'com.android.application' version '8.9.2' apply false }\n"},
            {root + "app/build.gradle",
                "plugins { id 'com.android.application' }\n\n" +
                "android {\n    namespace '" + packageName + "'\n    compileSdk 36\n" +
                "    defaultConfig {\n        applicationId '" + packageName + "'\n" +
                "        minSdk 24\n        targetSdk 36\n        versionCode 1\n" +
                "        versionName '1.0'\n        ndk { abiFilters 'arm64-v8a', 'armeabi-v7a', 'x86_64' }\n" +
                "        externalNativeBuild { cmake { cppFlags '-std=c++17' } }\n    }\n" +
                "    externalNativeBuild { cmake { path 'src/main/cpp/CMakeLists.txt'; version '3.22.1' } }\n}\n"},
            {root + "app/src/main/AndroidManifest.xml",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n" +
                "<manifest xmlns:android=\"http://schemas.android.com/apk/res/android\">\n" +
                "  <application android:theme=\"@style/AppTheme\" android:label=\"" + escapeXml(rawName) + "\">\n" +
                "    <activity android:name=\".MainActivity\" android:exported=\"true\">\n" +
                "      <intent-filter><action android:name=\"android.intent.action.MAIN\"/><category android:name=\"android.intent.category.LAUNCHER\"/></intent-filter>\n" +
                "    </activity>\n  </application>\n</manifest>\n"},
            {root + "app/src/main/res/values/styles.xml",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<resources><style name=\"AppTheme\" parent=\"android:style/Theme.Material.Light.NoActionBar\"/></resources>\n"},
            {root + "app/src/main/java/" + packageName.replace('.', '/') + "/MainActivity.java", generatedActivity},
            {mainPath, generatedNative},
            {root + "app/src/main/cpp/CMakeLists.txt",
                "cmake_minimum_required(VERSION 3.22.1)\nproject(oxdroid_native)\n" +
                "add_library(oxdroid_native SHARED native-lib.cpp)\n" +
                "find_library(log-lib log)\ntarget_link_libraries(oxdroid_native ${log-lib})\n"}
        };
        return persistGeneratedProject(context, root, mainPath, files);
    }

    /** Creates a Kotlin Android application using Jetpack Compose. */
    public static synchronized String createKotlinCompose(Context context, String rawName) {
        if (ProjectName.validationError(rawName) != null) return null;
        String slug = ProjectName.fileStem(rawName);
        String packageName = "com.oxdroid." + slug.replace('-', '_');
        String root = "projects/" + slug + "/";
        String mainPath = root + "app/src/main/java/" + packageName.replace('.', '/') + "/MainActivity.kt";
        if (EngineCore.workspaceEntryExists(context, root)) return null;

        String kotlinActivity =
            "package " + packageName + "\n\n" +
            "import android.os.Bundle\n" +
            "import androidx.activity.ComponentActivity\n" +
            "import androidx.activity.compose.setContent\n" +
            "import androidx.compose.foundation.layout.Arrangement\n" +
            "import androidx.compose.foundation.layout.Column\n" +
            "import androidx.compose.foundation.layout.fillMaxSize\n" +
            "import androidx.compose.foundation.layout.padding\n" +
            "import androidx.compose.material3.MaterialTheme\n" +
            "import androidx.compose.material3.Surface\n" +
            "import androidx.compose.material3.Text\n" +
            "import androidx.compose.ui.Alignment\n" +
            "import androidx.compose.ui.Modifier\n" +
            "import androidx.compose.ui.unit.dp\n\n" +
            "class MainActivity : ComponentActivity() {\n" +
            "    override fun onCreate(savedInstanceState: Bundle?) {\n" +
            "        super.onCreate(savedInstanceState)\n" +
            "        setContent {\n" +
            "            MaterialTheme {\n" +
            "                Surface(modifier = Modifier.fillMaxSize()) {\n" +
            "                    Column(\n" +
            "                        modifier = Modifier.fillMaxSize().padding(24.dp),\n" +
            "                        verticalArrangement = Arrangement.Center,\n" +
            "                        horizontalAlignment = Alignment.CenterHorizontally\n" +
            "                    ) {\n" +
            "                        Text(\"Welcome to " + ProjectName.javaStringContent(rawName) + "\", style = MaterialTheme.typography.headlineMedium)\n" +
            "                        Text(\"Your Kotlin + Compose project is ready.\")\n" +
            "                    }\n" +
            "                }\n" +
            "            }\n" +
            "        }\n" +
            "    }\n}\n";

        String[][] files = {
            {root + "settings.gradle",
                "pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }\n" +
                "dependencyResolutionManagement { repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS); repositories { google(); mavenCentral() } }\n" +
                "rootProject.name = '" + slug + "'\ninclude ':app'\n"},
            {root + "build.gradle",
                "plugins {\n" +
                "    id 'com.android.application' version '8.9.2' apply false\n" +
                "    id 'org.jetbrains.kotlin.android' version '2.4.10' apply false\n" +
                "    id 'org.jetbrains.kotlin.plugin.compose' version '2.4.10' apply false\n}\n"},
            {root + "app/build.gradle",
                "plugins { id 'com.android.application'; id 'org.jetbrains.kotlin.android'; id 'org.jetbrains.kotlin.plugin.compose' }\n\n" +
                "android { namespace '" + packageName + "'; compileSdk 36\n" +
                "    defaultConfig { applicationId '" + packageName + "'; minSdk 24; targetSdk 36; versionCode 1; versionName '1.0' }\n" +
                "    buildFeatures { compose true }\n}\n\n" +
                "dependencies {\n" +
                "    implementation platform('androidx.compose:compose-bom:2024.12.01')\n" +
                "    implementation 'androidx.activity:activity-compose:1.10.1'\n" +
                "    implementation 'androidx.compose.ui:ui'\n" +
                "    implementation 'androidx.compose.ui:ui-tooling-preview'\n" +
                "    implementation 'androidx.compose.material3:material3'\n" +
                "    debugImplementation 'androidx.compose.ui:ui-tooling'\n}\n"},
            {root + "app/src/main/AndroidManifest.xml",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n" +
                "<manifest xmlns:android=\"http://schemas.android.com/apk/res/android\">\n" +
                "  <application android:theme=\"@style/AppTheme\" android:label=\"" + escapeXml(rawName) + "\">\n" +
                "    <activity android:name=\".MainActivity\" android:exported=\"true\">\n" +
                "      <intent-filter><action android:name=\"android.intent.action.MAIN\"/><category android:name=\"android.intent.category.LAUNCHER\"/></intent-filter>\n" +
                "    </activity>\n  </application>\n</manifest>\n"},
            {root + "app/src/main/res/values/styles.xml",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<resources><style name=\"AppTheme\" parent=\"android:style/Theme.Material.Light.NoActionBar\"/></resources>\n"},
            {mainPath, kotlinActivity}
        };
        return persistGeneratedProject(context, root, mainPath, files);
    }

    /** Creates an Android app with an embedded Python 3.13 runtime via Chaquopy. */
    public static synchronized String createPythonAndroid(Context context, String rawName) {
        if (ProjectName.validationError(rawName) != null) return null;
        String slug = ProjectName.fileStem(rawName);
        String packageName = "com.oxdroid." + slug.replace('-', '_');
        String root = "projects/" + slug + "/";
        String mainPath = root + "app/src/main/python/main.py";
        if (EngineCore.workspaceEntryExists(context, root)) return null;

        String activity =
            "package " + packageName + ";\n\n" +
            "import android.app.Activity;\n" +
            "import android.os.Bundle;\n" +
            "import android.graphics.Typeface;\n" +
            "import android.widget.TextView;\n" +
            "import com.chaquo.python.PyObject;\n" +
            "import com.chaquo.python.Python;\n\n" +
            "public class MainActivity extends Activity {\n" +
            "    @Override protected void onCreate(Bundle state) {\n" +
            "        super.onCreate(state);\n" +
            "        TextView output = new TextView(this);\n" +
            "        output.setPadding(32, 48, 32, 48);\n" +
            "        output.setTextSize(20);\n" +
            "        output.setTypeface(Typeface.MONOSPACE);\n" +
            "        try {\n" +
            "            PyObject module = Python.getInstance().getModule(\"main\");\n" +
            "            output.setText(module.callAttr(\"get_message\").toString());\n" +
            "        } catch (Exception error) {\n" +
            "            output.setText(\"Python bridge error: \" + error.getMessage());\n" +
            "        }\n" +
            "        setContentView(output);\n" +
            "    }\n}\n";

        String python =
            "# Python module embedded in this Android app with Chaquopy.\n" +
            "def get_message():\n" +
            "    return \"Python 3.13 is running inside this Android application.\"\n\n" +
            "def add_numbers(left, right):\n" +
            "    return left + right\n";

        String[][] files = {
            {root + "settings.gradle",
                "pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }\n" +
                "dependencyResolutionManagement { repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS); repositories { google(); mavenCentral() } }\n" +
                "rootProject.name = '" + slug + "'\ninclude ':app'\n"},
            {root + "build.gradle",
                "plugins {\n" +
                "    id 'com.android.application' version '8.9.2' apply false\n" +
                "    id 'com.chaquo.python' version '17.2.0' apply false\n}\n"},
            {root + "app/build.gradle",
                "plugins { id 'com.android.application'; id 'com.chaquo.python' }\n\n" +
                "android {\n" +
                "    namespace '" + packageName + "'\n" +
                "    compileSdk 36\n" +
                "    defaultConfig {\n" +
                "        applicationId '" + packageName + "'\n" +
                "        minSdk 24\n        targetSdk 36\n" +
                "        versionCode 1\n        versionName '1.0'\n" +
                "        ndk { abiFilters 'arm64-v8a', 'x86_64' }\n" +
                "    }\n}\n\n" +
                "chaquopy { defaultConfig { version = '3.13'; pip { install '-r', 'requirements.txt' } } }\n"},
            {root + "app/src/main/AndroidManifest.xml",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n" +
                "<manifest xmlns:android=\"http://schemas.android.com/apk/res/android\">\n" +
                "  <application android:name=\"com.chaquo.python.android.PyApplication\" android:theme=\"@style/AppTheme\" android:label=\"" + escapeXml(rawName) + "\">\n" +
                "    <activity android:name=\".MainActivity\" android:exported=\"true\">\n" +
                "      <intent-filter><action android:name=\"android.intent.action.MAIN\"/><category android:name=\"android.intent.category.LAUNCHER\"/></intent-filter>\n" +
                "    </activity>\n  </application>\n</manifest>\n"},
            {root + "app/src/main/res/values/styles.xml",
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<resources><style name=\"AppTheme\" parent=\"android:style/Theme.Material.Light.NoActionBar\"/></resources>\n"},
            {root + "app/src/main/java/" + packageName.replace('.', '/') + "/MainActivity.java", activity},
            {mainPath, python},
            {root + "app/requirements.txt",
                "# Add pinned Python packages supported by Chaquopy Android wheels.\n"},
            {root + "PYTHON_ANDROID_README.md",
                "# Python Android project\n\n" +
                "This starter embeds Python 3.13 in the Android application using Chaquopy 17.2.0.\n" +
                "Python source belongs in app/src/main/python. Java/Kotlin UI code calls Python modules through Chaquopy's Java API.\n\n" +
                "Build with the generated Gradle Wrapper on a compatible build host. Install Python 3.13 on the build host when Chaquopy needs build-time Python. Add pinned packages to app/requirements.txt; the generated Gradle script installs this file.\n" +
                "The selected ABIs are arm64-v8a and x86_64. Some Python packages or operating-system modules are not available on Android.\n" +
                "This template does not enable arbitrary source execution inside OxDroid's own process.\n"}
        };
        return persistGeneratedProject(context, root, mainPath, files);
    }

    private static String persistGeneratedProject(
        Context context, String root, String mainPath, String[][] generatedFiles
    ) {
        if (EngineCore.workspaceEntryExists(context, root)) return null;
        try {
            for (String[] generatedFile : generatedFiles) {
                if (!EngineCore.saveFile(context, generatedFile[0], generatedFile[1])) {
                    EngineCore.deleteWorkspaceTree(context, root);
                    return null;
                }
            }
            String[][] wrapperAssets = {
                {"templates/gradle-wrapper/gradle-wrapper.jar", root + "gradle/wrapper/gradle-wrapper.jar"},
                {"templates/gradle-wrapper/gradlew", root + "gradlew"},
                {"templates/gradle-wrapper/gradlew.bat", root + "gradlew.bat"},
                {"templates/gradle-wrapper/NOTICE.txt", root + "gradle/wrapper/NOTICE.txt"}
            };
            for (String[] wrapper : wrapperAssets) {
                if (!EngineCore.copyBundledAsset(context, wrapper[0], wrapper[1])) {
                    EngineCore.deleteWorkspaceTree(context, root);
                    return null;
                }
            }
            File launcher = new File(EngineCore.getWorkspaceDir(context), root + "gradlew");
            if (!launcher.setExecutable(true, true)) {
                EngineCore.deleteWorkspaceTree(context, root);
                return null;
            }
            String[][] wrapperMetadata = {
                {root + ".gitignore", ".gradle/\nbuild/\n**/build/\nlocal.properties\n*.iml\n.idea/\n"},
                {root + "gradle/wrapper/gradle-wrapper.properties",
                    "distributionBase=GRADLE_USER_HOME\n" +
                    "distributionPath=wrapper/dists\n" +
                    "distributionUrl=https\\://services.gradle.org/distributions/gradle-8.11.1-bin.zip\n" +
                    "networkTimeout=30000\nvalidateDistributionUrl=true\n" +
                    "zipStoreBase=GRADLE_USER_HOME\nzipStorePath=wrapper/dists\n"}
            };
            for (String[] metadata : wrapperMetadata) {
                if (!EngineCore.saveFile(context, metadata[0], metadata[1])) {
                    EngineCore.deleteWorkspaceTree(context, root);
                    return null;
                }
            }
            return mainPath;
        } catch (RuntimeException error) {
            EngineCore.deleteWorkspaceTree(context, root);
            return null;
        }
    }

    private static String basicActivity(String packageName) {
        return "package " + packageName + ";\n\nimport android.app.Activity;\nimport android.os.Bundle;\n\npublic class MainActivity extends Activity {\n    @Override public void onCreate(Bundle state) {\n        super.onCreate(state);\n        setContentView(R.layout.activity_main);\n    }\n}\n";
    }

    private static String videoActivity(String packageName) {
        return "package " + packageName + ";\n\n" +
                "import android.app.Activity;\nimport android.os.Bundle;\nimport android.widget.Toast;\n\n" +
                "public class MainActivity extends Activity {\n" +
                "    @Override public void onCreate(Bundle state) {\n" +
                "        super.onCreate(state); setContentView(R.layout.activity_main);\n" +
                "        findViewById(R.id.search_button).setOnClickListener(v -> Toast.makeText(this, \"Connect your API to search videos\", Toast.LENGTH_SHORT).show());\n" +
                "        findViewById(R.id.upload_button).setOnClickListener(v -> Toast.makeText(this, \"Add your authorized upload endpoint\", Toast.LENGTH_SHORT).show());\n" +
                "    }\n}\n";
    }

    private static String basicLayout() {
        return "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<LinearLayout xmlns:android=\"http://schemas.android.com/apk/res/android\" android:orientation=\"vertical\" android:padding=\"24dp\" android:layout_width=\"match_parent\" android:layout_height=\"match_parent\"><TextView android:text=\"Welcome to your Android app\" android:textSize=\"24sp\" android:layout_width=\"wrap_content\" android:layout_height=\"wrap_content\" /></LinearLayout>\n";
    }

    private static String videoLayout() {
        return "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n" +
                "<ScrollView xmlns:android=\"http://schemas.android.com/apk/res/android\" android:layout_width=\"match_parent\" android:layout_height=\"match_parent\"><LinearLayout android:orientation=\"vertical\" android:padding=\"16dp\" android:layout_width=\"match_parent\" android:layout_height=\"wrap_content\">" +
                "<TextView android:text=\"Video App Starter\" android:textStyle=\"bold\" android:textSize=\"26sp\" android:layout_width=\"wrap_content\" android:layout_height=\"wrap_content\" />" +
                "<EditText android:id=\"@+id/search_input\" android:hint=\"Search videos\" android:layout_width=\"match_parent\" android:layout_height=\"wrap_content\" />" +
                "<Button android:id=\"@+id/search_button\" android:text=\"Search\" android:layout_width=\"match_parent\" android:layout_height=\"wrap_content\" />" +
                "<TextView android:text=\"Connect a backend API for feed, auth, upload, comments and subscriptions.\" android:paddingTop=\"20dp\" android:layout_width=\"match_parent\" android:layout_height=\"wrap_content\" />" +
                "<Button android:id=\"@+id/upload_button\" android:text=\"Upload authorized video\" android:layout_width=\"match_parent\" android:layout_height=\"wrap_content\" />" +
                "</LinearLayout></ScrollView>\n";
    }

    private static String escapeXml(String value) {
        return value == null ? "New App" : value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;").replace("'", "&apos;");
    }
}
