#!/usr/bin/env bash
# TheRobotStudio が公開している SO-101 の MuJoCo モデルを models/so101/ に取得する。
# 第三者のファイル（SO-ARM100、Apache License 2.0）なのでリポジトリには含めず、必要なときにここから取る。
# 取得元は、測定に使ったモデルと同じ版に固定する（2026-09-20 に main から取った XML とメッシュ 13 個が、
# このコミットのものと git のハッシュで一致した）。
set -euo pipefail

REV="aec17bbc256d1a7342d53aaa4950595d4c30b40d"
BASE="https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/$REV/Simulation/SO101"
DEST="$(cd "$(dirname "$0")/.." && pwd)/models/so101"

mkdir -p "$DEST/assets"
curl -fsS -o "$DEST/so101_new_calib.xml" "$BASE/so101_new_calib.xml"

# XML が参照しているメッシュだけを取る
grep -o 'file="[^"]*\.stl"' "$DEST/so101_new_calib.xml" | sed 's/file="//;s/"//' | while read -r mesh; do
    curl -fsS -o "$DEST/assets/$mesh" "$BASE/assets/$mesh"
done

echo "取得先: $DEST"
ls "$DEST/assets" | wc -l | xargs echo "メッシュ数:"
