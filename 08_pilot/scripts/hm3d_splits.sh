#!/usr/bin/env bash
# Write scenes/train.txt and scenes/val.txt from HM3D's own train and val folders.
# usage: scripts/hm3d_splits.sh data/scene_datasets/hm3d
set -euo pipefail
root=$(realpath "$1")
mkdir -p scenes
for split in train val; do
  [ -d "$root/$split" ] || { echo "no folder $root/$split"; exit 1; }
  find -L "$root/$split" -name '*.basis.glb' | sort > "scenes/$split.txt"
  echo "$split: $(wc -l < "scenes/$split.txt") scenes"
  [ -s "scenes/$split.txt" ] || { echo "no .basis.glb files in $root/$split"; exit 1; }
done
