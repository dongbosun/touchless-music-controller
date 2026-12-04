#!/usr/bin/env bash
# Download the pretrained MediaPipe hand landmarker (used frozen, ~8 MB).
set -e
cd "$(dirname "$0")"
mkdir -p models
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
ls -lh models/hand_landmarker.task
