#!/usr/bin/env bash
# Verify that source can be restored from the GitHub remote into a clean directory.
set -euo pipefail
REMOTE="${1:-https://github.com/Web-Designer-Rohan/Neuralis.git}"
TMP="$(mktemp -d)"
git clone --depth 1 "$REMOTE" "$TMP/Neuralis"
cd "$TMP/Neuralis"
echo "commit: $(git rev-parse HEAD)"
echo "files: $(git ls-files | wc -l)"
test -f src/neuralis/model.py
test -f src/neuralis/train.py
test -f tests/test_model.py
test -f context/NEURALIS_MASTER_SPEC.md
echo "remote restore OK: $TMP/Neuralis"
rm -rf "$TMP"
