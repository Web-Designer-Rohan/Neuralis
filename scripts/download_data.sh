#!/usr/bin/env bash
# Download TinyStories V2 (GPT-4) from Hugging Face and record hashes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
BASE="https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
curl -sSL -o data/raw/TinyStoriesV2-GPT4-train.txt "$BASE/TinyStoriesV2-GPT4-train.txt"
curl -sSL -o data/raw/TinyStoriesV2-GPT4-valid.txt "$BASE/TinyStoriesV2-GPT4-valid.txt"
(cd data/raw && sha256sum TinyStoriesV2-GPT4-train.txt TinyStoriesV2-GPT4-valid.txt > raw.sha256)
cat data/raw/raw.sha256
