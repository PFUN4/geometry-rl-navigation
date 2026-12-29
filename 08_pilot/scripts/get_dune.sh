#!/usr/bin/env bash
# DUNE's code at a fixed version, and its small encoder (110 MB). It runs on Python 3.9.
set -euo pipefail
[ -d third_party/dune ] || git clone https://github.com/naver/dune third_party/dune
git -C third_party/dune checkout -q 1e1a111c287b674b7af546e7b74db42255e9bcfa
mkdir -p weights
file=weights/dune_vitsmall14_336.pth
[ -f "$file" ] || { curl -fL https://download.europe.naverlabs.com/dune/dune_vitsmall14_336.pth -o "$file.part"
  mv "$file.part" "$file"; }
echo "saved $file"
