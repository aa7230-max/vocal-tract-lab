#!/bin/sh
# 저장소가 이미 만들어진 뒤 실행: 푸시 → Pages 상태 확인(가능하면 활성화) → 라이브 URL 확인
set -e
cd "$(dirname "$0")"
REPO="aa7230-max/vocal-tract-lab"
URL="https://aa7230-max.github.io/vocal-tract-lab/"

if ! gh repo view "$REPO" >/dev/null 2>&1; then
  echo "ERROR: $REPO 저장소가 없습니다. 먼저 저장소를 만들어 주세요."
  exit 1
fi

git add -A
if ! git diff --cached --quiet; then
  git -c user.name="하승룡" -c user.email="aa7230@naver.com" commit -m "성대·발성 랩 업데이트"
fi

git remote get-url origin >/dev/null 2>&1 || git remote add origin "https://github.com/$REPO.git"
if ! git push -u origin HEAD:main; then
  echo "push rejected — 저장소에 이미 커밋이 있어 병합 후 다시 시도합니다"
  git fetch origin main
  git -c user.name="하승룡" -c user.email="aa7230@naver.com" rebase origin/main || {
    echo "rebase 실패 — 수동 확인 필요"; exit 1; }
  git push -u origin HEAD:main
fi
echo "pushed."

if gh api "repos/$REPO/pages" >/dev/null 2>&1; then
  echo "pages already enabled"
else
  echo "trying to enable pages…"
  gh api -X POST "repos/$REPO/pages" -f "source[branch]=main" -f "source[path]=/" >/dev/null 2>&1 \
    && echo "pages enabled" \
    || echo "pages enable failed (권한 없음) — 저장소 Settings > Pages 에서 main / (root) 를 선택해야 합니다"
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
