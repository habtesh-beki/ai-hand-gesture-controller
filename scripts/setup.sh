#!/usr/bin/env bash
# Create the virtualenv, install dependencies and download the hand model.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p models
[ -f models/hand_landmarker.task ] || curl -fL -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
