#!/usr/bin/env bash
# The pilot: arms A, B, C, D, H, F with three seeds. Stop it at any time and run it again to resume.
# To leave out path length: ARMS="A B C D F" scripts/run_pilot.sh
# Extra settings go to every run, e.g. scripts/run_pilot.sh num_envs=16
set -euo pipefail
steps=${STEPS:-10000000}
out=${OUT:-runs/pilot}
# One seed of every arm first, so a problem or a flat baseline shows up after a third of the cost.
for seed in ${SEEDS:-0 1 2}; do
  for arm in ${ARMS:-A B C D H F}; do
    python -m geonav train --arm "$arm" --seed "$seed" --scenes scenes/train.txt \
      --out "$out/${arm}_${seed}" "total_steps=$steps" "$@"
  done
done
[ -f scenes/val_episodes.json ] || \
  python -m geonav episodes --scenes scenes/val.txt --out scenes/val_episodes.json --per-bin "${PER_BIN:-14}"
# A run saves at the first update past total_steps, so take the last policy of each run.
last=$(for d in "$out"/*/; do ls -v "$d"policy_*.pt | tail -1; done)
python -m geonav evaluate --episodes scenes/val_episodes.json --policy $last
python -m geonav report $(for p in $last; do e=${p/policy_/eval_}; echo "${e%.pt}.json"; done)
