#!/bin/sh
# GitHub 저장소 생성(또는 갱신) → 푸시 → Pages 활성화 → 라이브 URL 확인
# 사용: sh deploy.sh   (work/vocal-tract-lab-deploy 에서 실행)
set -e
cd "$(dirname "$0")"
REPO="aa7230-max/vocal-tract-lab"
URL="https://aa7230-max.github.io/vocal-tract-lab/"

git add -A
if ! git diff --cached --quiet; then
  git -c user.name="하승룡" -c user.email="aa7230@naver.com" commit -m "성대·발성 랩 업데이트"
fi

if gh repo view "$REPO" >/dev/null 2>&1; then
  echo "repo exists — pushing"
  git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$REPO.git"
  git push -u origin HEAD:main
else
  echo "creating repo $REPO"
  gh repo create "$REPO" --public --description "성대 진동과 성도 공명을 눈으로 보는 발성 분석 웹앱" --source . --remote origin --push
fi

# GitHub Pages (main 브랜치 루트)
if gh api "repos/$REPO/pages" >/dev/null 2>&1; then
  echo "pages already enabled"
else
  gh api -X POST "repos/$REPO/pages" -f "source[branch]=main" -f "source[path]=/"
fi

echo "waiting for the live URL…"
i=0
while [ $i -lt 30 ]; do
  code=$(curl -s -o /dev/null -w "%{http_code}" "$URL")
  echo "  $i: HTTP $code"
  [ "$code" = "200" ] && break
  i=$((i + 1))
  sleep 10
done
