package com.seacat.vocaltractlab;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.Settings;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import java.util.ArrayList;
import java.util.List;

/**
 * 성대·발성 랩 웹앱(https://aa7230-max.github.io/vocal-tract-lab/)을 그대로 띄우는 얇은 껍데기.
 * 웹은 GitHub Pages에서 계속 갱신되므로, 이 껍데기는 한 번만 설치하면 된다.
 *
 * 카메라 라이브 코칭을 위해 v1.1.1부터 CAMERA·RECORD_AUDIO 런타임 권한과
 * WebView의 RESOURCE_VIDEO_CAPTURE / RESOURCE_AUDIO_CAPTURE 승인을 함께 처리한다.
 * 웹 쪽은 window.AndroidShell 로 권한 상태를 확인하고 앱 설정 화면을 바로 열 수 있다.
 */
public class MainActivity extends Activity {

    private static final String APK_VERSION = "1.1.1";
    private static final String START_URL = "https://aa7230-max.github.io/vocal-tract-lab/?apk=" + APK_VERSION;
    private static final String SITE_HOST = "aa7230-max.github.io";
    private static final String BACKGROUND_COLOR = "#0b1020";
    private static final String PREFS = "vtl.shell";
    private static final String KEY_ASKED = "askedPermissions";

    private static final int REQ_START = 4210;
    private static final int REQ_WEB = 4211;

    private WebView webView;
    private PermissionRequest pendingRequest;

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        final int background = Color.parseColor(BACKGROUND_COLOR);
        getWindow().setBackgroundDrawable(new ColorDrawable(background));
        getWindow().setStatusBarColor(background);
        getWindow().setNavigationBarColor(background);

        webView = new WebView(this);
        webView.setBackgroundColor(background);
        webView.setOverScrollMode(WebView.OVER_SCROLL_NEVER);
        webView.setVerticalScrollBarEnabled(false);
        webView.setHorizontalScrollBarEnabled(false);
        setContentView(webView);

        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setDatabaseEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        // 웹을 고치면 다음 실행에 바로 반영되도록 캐시를 쓰지 않는다.
        settings.setCacheMode(WebSettings.LOAD_NO_CACHE);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(true);
        settings.setSupportZoom(false);
        settings.setBuiltInZoomControls(false);
        settings.setDisplayZoomControls(false);

        // 카메라·마이크 상태를 웹이 직접 물어볼 수 있게 한다(권한 안내를 정확히 하기 위해).
        webView.addJavascriptInterface(new ShellBridge(), "AndroidShell");

        webView.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                String scheme = uri.getScheme() == null ? "" : uri.getScheme();
                if (!"http".equals(scheme) && !"https".equals(scheme)) {
                    // mailto:, tel: 등은 기기 기본 앱으로 넘긴다.
                    openExternally(uri);
                    return true;
                }
                if (isInAppUrl(uri)) {
                    return false;
                }
                // APK 내려받기·바깥 링크는 브라우저로 넘긴다.
                openExternally(uri);
                return true;
            }
        });

        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onPermissionRequest(final PermissionRequest request) {
                runOnUiThread(new Runnable() {
                    @Override
                    public void run() {
                        handleWebPermissionRequest(request);
                    }
                });
            }

            @Override
            public void onPermissionRequestCanceled(PermissionRequest request) {
                if (pendingRequest == request) {
                    pendingRequest = null;
                }
            }
        });

        // 마이크·카메라를 함께 쓸 수 있도록 시작할 때 한 번에 묻는다.
        // (v1.0.0은 CAMERA 권한 선언이 없어 설정에 카메라 항목이 나타나지 않았다.)
        requestStartPermissions();

        webView.loadUrl(START_URL);
    }

    /** 시작 시 권한 팝업 — 이미 있으면 묻지 않고 넘어간다. */
    private void requestStartPermissions() {
        List<String> needed = new ArrayList<>();
        if (!hasPermission(Manifest.permission.RECORD_AUDIO)) needed.add(Manifest.permission.RECORD_AUDIO);
        if (!hasPermission(Manifest.permission.CAMERA)) needed.add(Manifest.permission.CAMERA);
        if (needed.isEmpty()) return;
        markAsked();
        requestPermissions(needed.toArray(new String[0]), REQ_START);
    }

    private boolean isInAppUrl(Uri uri) {
        String host = uri.getHost();
        return host != null && host.equalsIgnoreCase(SITE_HOST);
    }

    private void openExternally(Uri uri) {
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, uri));
        } catch (ActivityNotFoundException ignored) {
            // 열 수 있는 앱이 없으면 조용히 넘어간다.
        }
    }

    private boolean hasPermission(String permission) {
        return checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED;
    }

    private boolean hasCamera() {
        return hasPermission(Manifest.permission.CAMERA);
    }

    private boolean hasAudio() {
        return hasPermission(Manifest.permission.RECORD_AUDIO);
    }

    private void markAsked() {
        try {
            SharedPreferences p = getSharedPreferences(PREFS, Context.MODE_PRIVATE);
            p.edit().putBoolean(KEY_ASKED, true).apply();
        } catch (Exception ignored) {
            // 저장 실패는 동작에 영향을 주지 않는다.
        }
    }

    private boolean everAsked() {
        try {
            return getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(KEY_ASKED, false);
        } catch (Exception e) {
            return false;
        }
    }

    /** "다시 묻지 않음"까지 거부된 상태 — 이때는 앱 설정으로 보내야 한다. */
    private boolean isPermanentlyDenied(String permission) {
        if (hasPermission(permission)) return false;
        if (!everAsked()) return false;
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.M) return false;
        return !shouldShowRequestPermissionRationale(permission);
    }

    /** 웹의 getUserMedia(마이크·카메라) 요청을 안드로이드 권한과 이어 준다. */
    private void handleWebPermissionRequest(PermissionRequest request) {
        String[] resources = request.getResources() == null ? new String[0] : request.getResources();
        boolean wantsAudio = false, wantsVideo = false;
        for (String resource : resources) {
            if (PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(resource)) wantsAudio = true;
            else if (PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(resource)) wantsVideo = true;
        }
        if (!wantsAudio && !wantsVideo) {
            request.deny();
            return;
        }
        List<String> grant = new ArrayList<>();
        List<String> needed = new ArrayList<>();
        if (wantsAudio) {
            if (hasAudio()) grant.add(PermissionRequest.RESOURCE_AUDIO_CAPTURE);
            else needed.add(Manifest.permission.RECORD_AUDIO);
        }
        if (wantsVideo) {
            if (hasCamera()) grant.add(PermissionRequest.RESOURCE_VIDEO_CAPTURE);
            else needed.add(Manifest.permission.CAMERA);
        }
        if (needed.isEmpty()) {
            request.grant(grant.toArray(new String[0]));
            return;
        }
        // 이미 "다시 묻지 않음"이면 안드로이드는 창을 띄우지 않는다 → 거부하고 웹이 설정 안내를 띄운다.
        boolean anyPermanent = false;
        for (String perm : needed) {
            if (isPermanentlyDenied(perm)) anyPermanent = true;
        }
        if (anyPermanent) {
            request.deny();
            return;
        }
        pendingRequest = request;
        markAsked();
        requestPermissions(needed.toArray(new String[0]), REQ_WEB);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode != REQ_WEB && requestCode != REQ_START) return;
        PermissionRequest pending = pendingRequest;
        if (requestCode == REQ_START) {
            // 시작 팝업 결과 — 대기 중인 웹 요청이 있으면 그걸 이어서 승인한다.
            if (pending == null) return;
        }
        pendingRequest = null;
        if (pending == null) return;
        grantPendingResources(pending);
    }

    /** 지금 허용된 리소스만 골라 웹 요청을 승인한다(거부·부분 허용 모두 처리). */
    private void grantPendingResources(PermissionRequest request) {
        List<String> grant = new ArrayList<>();
        for (String resource : request.getResources()) {
            if (PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(resource) && hasAudio()) {
                grant.add(PermissionRequest.RESOURCE_AUDIO_CAPTURE);
            } else if (PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(resource) && hasCamera()) {
                grant.add(PermissionRequest.RESOURCE_VIDEO_CAPTURE);
            }
        }
        if (grant.isEmpty()) {
            request.deny();
        } else {
            request.grant(grant.toArray(new String[0]));
        }
    }

    /** 앱 설정 > 권한 화면을 바로 연다(카메라·마이크 항목이 여기에 있다). */
    private void openAppSettings() {
        try {
            Intent intent = new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS);
            intent.setData(Uri.parse("package:" + getPackageName()));
            startActivity(intent);
        } catch (ActivityNotFoundException ignored) {
            // 설정 앱을 찾지 못하면 아무것도 하지 않는다.
        }
    }

    /** 웹에서 부르는 다리 — window.AndroidShell.* */
    private class ShellBridge {
        @JavascriptInterface
        public String version() {
            return APK_VERSION;
        }

        @JavascriptInterface
        public boolean hasCamera() {
            return hasPermission(Manifest.permission.CAMERA);
        }

        @JavascriptInterface
        public boolean hasAudio() {
            return hasPermission(Manifest.permission.RECORD_AUDIO);
        }

        @JavascriptInterface
        public boolean cameraPermanentlyDenied() {
            return isPermanentlyDenied(Manifest.permission.CAMERA);
        }

        @JavascriptInterface
        public boolean audioPermanentlyDenied() {
            return isPermanentlyDenied(Manifest.permission.RECORD_AUDIO);
        }

        /** 카메라·마이크를 다시 요청한다(이미 허용돼 있으면 안 물어본다). */
        @JavascriptInterface
        public void requestPermissions() {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    requestStartPermissions();
                }
            });
        }

        @JavascriptInterface
        public void openAppSettings() {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    MainActivity.this.openAppSettings();
                }
            });
        }
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (webView != null) {
            webView.onResume();
        }
        // 설정에서 권한을 켜고 돌아온 경우, 대기 중인 웹 요청을 바로 승인한다.
        if (pendingRequest != null) {
            final PermissionRequest pending = pendingRequest;
            pendingRequest = null;
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    grantPendingResources(pending);
                }
            });
        }
    }

    @Override
    protected void onPause() {
        if (webView != null) {
            webView.onPause();
        }
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        if (webView != null) {
            webView.loadUrl("about:blank");
            webView.destroy();
            webView = null;
        }
        super.onDestroy();
    }
}
