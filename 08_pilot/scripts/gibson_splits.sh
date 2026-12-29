#!/usr/bin/env bash
# Write scenes/train.txt (72 scenes) and scenes/val.txt (14 scenes) for Gibson.
# usage: scripts/gibson_splits.sh <folder with the .glb files> <unzipped pointnav gibson v1 folder>
# Habitat's published PointNav episodes define the split, one file per scene.
set -euo pipefail
glb=$(realpath "$1"); episodes=$2
mkdir -p scenes
for split in train val; do
  for f in "$episodes/$split/content/"*.json.gz; do
    echo "$glb/$(basename "$f" .json.gz).glb"
  done | sort > "scenes/$split.txt"
  echo "$split: $(wc -l < "scenes/$split.txt") scenes"
  while read -r s; do [ -f "$s" ] || echo "missing: $s"; done < "scenes/$split.txt"
done
