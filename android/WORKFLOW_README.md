# APK 자동 빌드 워크플로우 (`android-workflow.yml`)

GitHub Actions로 디버그 APK를 만들어 Release에 올리는 워크플로우입니다.
내용은 이 폴더의 `android-workflow.yml` 파일과 같습니다(같은 파일: `downloads/vocal-tract-lab-android.yml`).

## 지금 상태 — 피클이 직접 올릴 수 없음

피클의 GitHub 앱 권한에 `workflows` 가 없어서 `.github/workflows/android.yml` 푸시가 거절되었습니다.

```
! [remote rejected] HEAD -> main (refusing to allow a GitHub App to create or update workflow
`.github/workflows/android.yml` without `workflows` permission)
error: failed to push some refs to 'https://github.com/aa7230-max/vocal-tract-lab.git'
```

## 올리는 방법 (둘 중 하나)

### 1) GitHub 웹에서 직접 파일 만들기 (가장 빠름)

1. https://github.com/aa7230-max/vocal-tract-lab/new/main/.github/workflows 접속
   (또는 저장소 → **Add file → Create new file**)
2. 파일 이름: `.github/workflows/android.yml`
3. `android-workflow.yml` 내용을 그대로 붙여넣고 **Commit changes**
4. **Actions** 탭 → 왼쪽 **Android APK** → **Run workflow** 로 한 번 실행

### 2) 피클에 `workflows` 권한 주기

https://github.com/apps/pickle/installations/new 에서 `aa7230-max/vocal-tract-lab` 저장소를
다시 연결하면서 **Workflows** 권한을 켜면, 다음부터 피클이 이 파일을 직접 커밋·푸시할 수 있습니다.
이후에는 `android/` 를 고칠 때마다 APK가 자동으로 다시 빌드됩니다.

## 워크플로우가 하는 일

- `workflow_dispatch` 수동 실행, 또는 `android/**` 나 이 워크플로우 파일이 푸시될 때 실행
- `actions/checkout@v4` → `actions/setup-java@v4` (temurin 17) → `gradle/actions/setup-gradle@v4` (Gradle 8.7)
- `android/` 에서 `gradle assembleDebug --no-daemon`
- `app/build/outputs/apk/debug/app-debug.apk` 를 `vocal-tract-lab.apk` 로 복사
- 아티팩트 업로드 + `apk-latest` 태그 Release에 `vocal-tract-lab.apk` 업로드 (`contents: write`)

## 설치 링크 (워크플로우가 한 번 성공한 뒤)

```
https://github.com/aa7230-max/vocal-tract-lab/releases/latest/download/vocal-tract-lab.apk
```

이 주소는 `apk-latest` 릴리스가 갱신될 때마다 최신 APK를 가리킵니다.
