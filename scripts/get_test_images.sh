#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p tests/fixtures && cd tests/fixtures
for f in pointing_up pointing_up_rotated victory fist thumb_up right_hands; do
  curl -fsSL -O "https://storage.googleapis.com/mediapipe-assets/$f.jpg"
done
