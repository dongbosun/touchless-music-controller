#!/usr/bin/env bash
# Download a 31.8k-image, 384p sample of HaGRID (~1 GB) from Hugging Face (Mac).
# Source: https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p (CC BY-SA 4.0)
set -e
cd "$(dirname "$0")"
mkdir -p data/raw
curl -L -o data/hagrid-sample-30k-384p.zip \
  https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip
unzip -q data/hagrid-sample-30k-384p.zip -d data/raw
echo "Annotation files:"; find data/raw -name "*.json" | head -20
echo "Images: $(find data/raw -name '*.jpg' | wc -l)"
