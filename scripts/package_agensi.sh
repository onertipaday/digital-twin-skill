#!/usr/bin/env bash
# Package a clean, agentskills.io / Agensi-compliant ZIP archive (root folder matches SKILL.md `name`).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SKILL_NAME="$(sed -n 's/^name:[[:space:]]*//p' "$REPO_DIR/SKILL.md" | head -n 1 | tr -d '\r')"

if [ -z "$SKILL_NAME" ]; then
  echo "Error: could not parse 'name:' from $REPO_DIR/SKILL.md" >&2
  exit 1
fi

OUT_DIR="$REPO_DIR/dist"
OUT_ZIP="$OUT_DIR/${SKILL_NAME}.zip"
TMP_STAGE="$(mktemp -d)"
trap 'rm -rf "$TMP_STAGE"' EXIT

mkdir -p "$OUT_DIR" "$TMP_STAGE/$SKILL_NAME"
cp "$REPO_DIR/SKILL.md" "$REPO_DIR/LICENSE" "$TMP_STAGE/$SKILL_NAME/"
cp -r "$REPO_DIR/scripts" "$REPO_DIR/references" "$TMP_STAGE/$SKILL_NAME/"
if [ -d "$REPO_DIR/assets" ]; then
  cp -r "$REPO_DIR/assets" "$TMP_STAGE/$SKILL_NAME/"
fi

# Strip dev/packaging artifacts from the distribution bundle
find "$TMP_STAGE/$SKILL_NAME" -name "__pycache__" -type d -exec rm -rf {} +
find "$TMP_STAGE/$SKILL_NAME" -name "*.pyc" -delete
rm -f "$TMP_STAGE/$SKILL_NAME/scripts/package_agensi.sh"

rm -f "$OUT_ZIP"
(cd "$TMP_STAGE" && zip -qr "$OUT_ZIP" "$SKILL_NAME")

echo "Packaged Agensi skill bundle -> $OUT_ZIP ($(du -h "$OUT_ZIP" | awk '{print $1}'))"
unzip -l "$OUT_ZIP"
