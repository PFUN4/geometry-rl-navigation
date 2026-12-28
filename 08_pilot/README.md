# Pilot: which geometric teacher helps a PPO image-goal policy?

The robot sees its camera image and a photo of the goal. It is trained with PPO in Habitat. During
training, one *teacher* loss can also push the vision network to understand geometry. The teacher
is then thrown away, and the policy runs on RGB alone.

This folder does not use the thesis code in `02_code/`.

| Arm | Training signal | Why it is here |
|---|---|---|
| A | PPO only | Baseline |
| B | PPO + predict the goal's relative pose and visibility | Labels are free from the simulator |
| C | PPO + predict coarse depth classes | The 2021 prior, so the one to beat |
| D | PPO + match VGGT features | Foundation-model teacher |
| H | PPO + predict the walking distance to the goal | Second-best RGB task in the 2021 paper. Optional |
| F | As D, but each frame gets another frame's target | Shows whether any gain comes from geometry |

Arm F controls for one teacher at a time. If B wins the pilot, rerun it with
`--control-teacher pose`.

## Run it on the DGX

**1. Install.** VGGT's installer asks for Python 3.10, but habitat-sim 0.3.3 needs 3.9. VGGT's code
runs on 3.9, so add it by path instead of installing it.

```bash
micromamba create -f environment.yml && micromamba activate geonav
git clone https://github.com/facebookresearch/vggt third_party/vggt
git -C third_party/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
export PYTHONPATH=$PWD:$PWD/third_party/vggt
```

**2. Check the machine.** This tests rendering, CUDA and whether the GPU is a MIG slice.

```bash
bash scripts/check_machine.sh
```

**3. Get the scenes.** The pilot uses [HM3D](https://github.com/matterport/habitat-matterport-3dresearch).
Gibson was the first choice, but Stanford's licence form was closed when checked on 28 December 2026.

1. Create a free Matterport account, open Settings, then Developer Tools, and request access under
   "Habitat - Matterport 3D Research Dataset". It is for academic, non-commercial use.
2. On the same page, create an API token. The secret is shown once. Never commit it or paste it in a
   chat.
3. Download the training and test buildings (27 GB and 3.3 GB) and list them:

```bash
read -rp "Token ID: " ID; read -rsp "Token secret: " SECRET; echo
python -m habitat_sim.utils.datasets_download --username "$ID" --password "$SECRET" \
  --uids hm3d_train_habitat_v0.2 hm3d_val_habitat_v0.2 --data-path data/
bash scripts/hm3d_splits.sh data/scene_datasets/hm3d
```

To try the code first, `hm3d_minival_habitat_v0.2` is a 390 MB sample.

If you do get Gibson, use `scripts/gibson_splits.sh` instead. Any `.glb` scans work:
`scenes/train.txt` and `scenes/val.txt` are lists with one path per line.

**4. Measure speed before anything else.** This prints steps per second for each arm, GPU memory,
and the projected cost of the pilot in GPU-days.

```bash
python -m geonav benchmark --scenes scenes/train.txt
```

**5. Run the pilot.** It resumes where it stopped if the job is killed.

```bash
bash scripts/run_pilot.sh
```

To leave out path length, run `ARMS="A B C D F" bash scripts/run_pilot.sh`.

It trains all arms, evaluates them on the same held-out episodes and prints the comparison table.
The test uses 14 episodes per building and difficulty (4,200 in all if there are 100 buildings). For
Gibson's 14 test buildings, set `PER_BIN=100` to get the same number.
Continue to the main study only if a geometric arm beats A, C and F across seeds, or if the ranking
of teachers is clear enough to be the finding.

## What keeps the comparison fair

- Arms differ in three settings only (`ARMS` in `geonav/config.py`), and a test enforces it.
- With the same seed, every arm starts from the same policy weights and random numbers.
- Every teacher reads the same feature map, before the GRU, and supervises the same number of
  frames. It cannot see the previous action or the memory.
- The teacher loss is scaled so that its gradient at that feature map stays near half the PPO gradient
  (`aux_grad_ratio`). The losses have different units, so equal weights would not be equal pushes.
- Evaluation renders RGB only, refuses scenes that were used in training, and gives every policy
  the same episodes and the same random numbers.
- Wall sliding is off.

## Choices to know about

- **Network:** early-fusion ResNet9 with a two-layer GRU, written from the description in
  [Monaci et al.](https://arxiv.org/abs/2507.01667). It is not their code, so do not expect their
  exact numbers.
- **Depth (arm C)** uses the target and loss of
  [Desai and Lee](https://openaccess.thecvf.com/content/WACV2021/papers/Desai_Auxiliary_Tasks_for_Efficient_Learning_of_Point-Goal_Navigation_WACV_2021_paper.pdf):
  the central half of the view, 4 x 4 cells, eight depth classes. Three things differ. Their head
  also reads the GRU state, they supervise every frame, and they use a fixed loss weight of 1. Ours
  follows the same rules as the other teachers instead. The paper does not list its bin edges, so
  `DEPTH_EDGES` in `geonav/geometry.py` is our choice.
- **Path length (arm H)** uses the same paper's loss, but not the same input. Their agent is told
  where the goal is. Ours only sees a photo of it, so when the goal is out of view the teacher can
  only be matched by an average guess. Expect less help than in their paper.
- **PPO settings** (32 environments, 64 steps, learning rate 2.5e-4) are common Habitat defaults,
  not values tuned for this task.
- **Short training:** goals start at up to 3 m and reach 10 m after 30% of training.
- **Time limit:** an episode that hits 1000 steps counts as ended, as in Habitat's own PPO.
- **VGGT** sees the current view and the goal together at 224 x 224. Set `vggt_pair=false` to show
  it the current view only. Its weights have
  [their own licence](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt).
- **Cost:** arms B and C also render depth and arm D also runs VGGT. Steps are equal across arms, but
  hours are not. `log.jsonl` records both, so report both.

## Tests

```bash
python -m pytest tests
```

They run without a GPU, using real habitat-sim on small generated rooms. VGGT's real code is tested
with random weights. The GPU, the VGGT weights and real scans are not covered.
