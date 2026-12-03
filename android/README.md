# 성대·발성 랩 안드로이드 껍데기 앱

`https://aa7230-max.github.io/vocal-tract-lab/` 를 전체화면 WebView로 띄우는 최소 구성 앱입니다.
웹 파일은 GitHub Pages에서 계속 갱신되므로 **앱은 한 번만 설치하면 되고, 이후 수정은 웹 푸시만으로 반영**됩니다.

## 구성

| 항목 | 값 |
| --- | --- |
| 앱 이름 | 성대·발성 랩 |
| applicationId | `com.seacat.vocaltractlab` |
| minSdk / targetSdk / compileSdk | 24 / 34 / 34 |
| AGP / Gradle / JDK | 8.5.2 / 8.7 / 17 |
| 권한 | `INTERNET`, `RECORD_AUDIO` (+ `MODIFY_AUDIO_SETTINGS`) |

## 웹 업데이트 즉시 반영 · 마이크

- `WebSettings.LOAD_NO_CACHE` 로 캐시를 쓰지 않아, 웹을 고치면 앱을 다시 열 때 바로 최신 화면이 뜹니다.
- `javaScriptEnabled`, `domStorageEnabled` 켜고 `mediaPlaybackRequiresUserGesture = false`.
- 앱 시작 시 `RECORD_AUDIO` 런타임 권한을 요청하고, 웹의 `getUserMedia` 요청은
  `WebChromeClient.onPermissionRequest` 에서 `RESOURCE_AUDIO_CAPTURE` 로 승인합니다.
  (권한이 아직 없으면 안드로이드 권한 창을 띄운 뒤, 허용되면 그 요청을 승인합니다.)
- 뒤로가기는 WebView 히스토리를 먼저 따라갑니다(`canGoBack()`).

## 빌드

로컬:

```bash
cd android
gradle assembleDebug          # 또는 Android Studio로 이 폴더를 열기
# 결과: app/build/outputs/apk/debug/app-debug.apk
```

GitHub Actions(`.github/workflows/android.yml`)에서도 같은 명령으로 빌드해
`vocal-tract-lab.apk` 이름으로 Release에 올립니다.

> 지금은 그 워크플로우가 저장소에 아직 올라가 있지 않습니다(피클 GitHub 앱에 `workflows` 권한이 없어 푸시 거절).
> 워크플로우 원본은 이 폴더의 `android-workflow.yml` 에 있고, 올리는 방법은 `WORKFLOW_README.md` 에 정리했습니다.

설치 링크(최신 APK):

```
https://github.com/aa7230-max/vocal-tract-lab/releases/latest/download/vocal-tract-lab.apk
```
