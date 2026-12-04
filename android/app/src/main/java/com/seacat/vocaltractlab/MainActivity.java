package com.seacat.vocaltractlab;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.net.Uri;
import android.os.Bundle;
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
 * 카메라 라이브 코칭을 위해 CAMERA 런타임 권한과 RESOURCE_VIDEO_CAPTURE 승인을 함께 처리한다.
 */
public class MainActivity extends Activity {

    private static final String APK_VERSION = "1.1.0";
    private static final String START_URL = "https://aa7230-max.github.io/vocal-tract-lab/?apk=" + APK_VERSION;
    private static final String SITE_HOST = "aa7230-max.github.io";
    private static final String BACKGROUND_COLOR = "#0b1020";
    private static final int REQUEST_AV = 4210;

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
                // APK 내려받기 등은 브라우저로 넘긴다.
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
        List<String> needed = new ArrayList<>();
        if (!hasPermission(Manifest.permission.RECORD_AUDIO)) needed.add(Manifest.permission.RECORD_AUDIO);
        if (!hasPermission(Manifest.permission.CAMERA)) needed.add(Manifest.permission.CAMERA);
        if (!needed.isEmpty()) {
            requestPermissions(needed.toArray(new String[0]), REQUEST_AV);
        }

        webView.loadUrl(START_URL);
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
            if (hasPermission(Manifest.permission.RECORD_AUDIO)) grant.add(PermissionRequest.RESOURCE_AUDIO_CAPTURE);
            else needed.add(Manifest.permission.RECORD_AUDIO);
        }
        if (wantsVideo) {
            if (hasPermission(Manifest.permission.CAMERA)) grant.add(PermissionRequest.RESOURCE_VIDEO_CAPTURE);
            else needed.add(Manifest.permission.CAMERA);
        }
        if (needed.isEmpty()) {
            request.grant(grant.toArray(new String[0]));
            return;
        }
        pendingRequest = request;
        requestPermissions(needed.toArray(new String[0]), REQUEST_AV);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode != REQUEST_AV) {
            return;
        }
        PermissionRequest pending = pendingRequest;
        pendingRequest = null;
        if (pending == null) {
            return;
        }
        List<String> grant = new ArrayList<>();
        for (String resource : pending.getResources()) {
            if (PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(resource) && hasPermission(Manifest.permission.RECORD_AUDIO)) {
                grant.add(PermissionRequest.RESOURCE_AUDIO_CAPTURE);
            } else if (PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(resource) && hasPermission(Manifest.permission.CAMERA)) {
                grant.add(PermissionRequest.RESOURCE_VIDEO_CAPTURE);
            }
        }
        if (grant.isEmpty()) {
            pending.deny();
        } else {
            pending.grant(grant.toArray(new String[0]));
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
