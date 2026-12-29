#!/usr/bin/env bash
# The pilot for one vision network, three seeds per arm. Run it again to resume after a stop.
#   NETWORK=resnet scripts/run_pilot.sh   the small network from scratch: arms A C R F
#   NETWORK=dune scripts/run_pilot.sh     the frozen DUNE network: arms A C D R F
#   NETWORK=dune ARMS="B N H" scripts/run_pilot.sh   then each part of the route teacher alone
# Extra settings go to every run, e.g. scripts/run_pilot.sh num_envs=16
set -euo pipefail
network=${NETWORK:-resnet}
case $network in
  resnet) arms="A C R F" ;;
  dune) arms="A C D R F" ;;
  *) echo "NETWORK must be resnet or dune" >&2; exit 1 ;;
esac
steps=${STEPS:-10000000}
out=${OUT:-runs/pilot_$network}
# One seed of every arm first, so a problem or a flat baseline shows up after a third of the cost.
for seed in ${SEEDS:-0 1 2}; do
  for arm in ${ARMS:-$arms}; do
    python -m geonav train --arm "$arm" --seed "$seed" --scenes scenes/train.txt \
      --out "$out/${arm}_${seed}" "network=$network" "total_steps=$steps" "$@"
  done
done
[ -f scenes/val_episodes.json ] || \
  python -m geonav episodes --scenes scenes/val.txt --out scenes/val_episodes.json --per-bin "${PER_BIN:-14}"
# A run saves at the first update past total_steps, so take the last policy of each run.
last=$(for d in "$out"/*/; do ls -v "$d"policy_*.pt | tail -1; done)
python -m geonav evaluate --episodes scenes/val_episodes.json --policy $last
python -m geonav report $(for p in $last; do e=${p/policy_/eval_}; echo "${e%.pt}.json"; done)
