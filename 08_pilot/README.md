# Pilot: does route geometry help a PPO image-goal policy?

The robot sees its camera image and a photo of the goal. It is trained with PPO in Habitat. During
training, one *teacher* loss can also push the network to understand geometry. The teacher is then
thrown away, and the policy runs on RGB alone.

This folder does not use the thesis code in `02_code/`.

| Arm | Training signal | Why it is here |
|---|---|---|
| A | PPO only | Baseline |
| C | PPO + predict coarse depth classes | Surface geometry, the 2021 prior |
| D | PPO + match VGGT features | Surface geometry from a 3D model |
| R | PPO + route geometry: the three signals below together | The proposed teacher |
| F | As R, but each frame gets another frame's targets | Shows whether any gain comes from geometry |
| B | PPO + predict the goal's relative pose and visibility | First part of R |
| N | PPO + predict which floor ahead can be reached | Second part of R |
| H | PPO + predict the walking distance to the goal | Third part of R |

Every arm runs with either vision network, set by `network`:

- `resnet`: the small ResNet9, trained from scratch on 112 x 112 images.
- `dune`: a frozen [DUNE](https://github.com/naver/dune) ViT-Small on 224 x 224 images, with a small
  trainable part that compares the view with the goal photo.

Arm F controls for one teacher at a time. To control for another, use `--control-teacher vggt`.

## Run it on the DGX

**1. Install.** VGGT's installer asks for Python 3.10, but habitat-sim 0.3.3 needs 3.9. VGGT's code
runs on 3.9, so add it by path instead of installing it.

```bash
micromamba create -f environment.yml && micromamba activate geonav
git clone https://github.com/facebookresearch/vggt third_party/vggt
git -C third_party/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
bash scripts/get_dune.sh
export PYTHONPATH=$PWD:$PWD/third_party/vggt:$PWD/third_party/dune
```

DUNE's repository had no licence file when checked on 28 December 2026. Ask its authors before you
publish anything that redistributes the weights.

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

**4. Test the idea before any PPO run.** This asks what frozen DUNE already knows. It predicts depth,
goal position, reachable floor and walking distance in unseen buildings, first with a linear readout
of DUNE and then with the policy's trainable layers.

```bash
python -m geonav probe --train scenes/train.txt --val scenes/val.txt --out runs/probe.json
```

Look at the gap column. The route teacher has something to add if depth is already explained well and
the route targets have a clear gap, with an interval that excludes 0. If DUNE already explains the
route targets, or if nothing can be learned from them, change the teacher before using more GPU
time. A single pair of images cannot show how far an unseen goal is, so expect little for "goal out of
view". The policy's memory may still learn that, and this test does not cover it.

**5. Measure speed.** This prints steps per second for each arm, GPU memory, and the projected cost of
the pilot in GPU-days.

```bash
python -m geonav benchmark --scenes scenes/train.txt --arms A C R F
python -m geonav benchmark --scenes scenes/train.txt --set network=dune
```

**6. Run the pilot.** It resumes where it stopped if the job is killed.

```bash
NETWORK=resnet bash scripts/run_pilot.sh
NETWORK=dune bash scripts/run_pilot.sh
NETWORK=dune ARMS="B N H" bash scripts/run_pilot.sh   # the parts of the route teacher
```

Each command trains the arms, evaluates them on the same held-out episodes and prints the comparison
table. The test uses 14 episodes per building and difficulty (4,200 in all if there are 100
buildings). For Gibson's 14 test buildings, set `PER_BIN=100` to get the same number.
Continue to the main study only if the route teacher beats A, C, D and F across seeds, or if the
ranking of teachers is clear enough to be the finding.

A finished run can be made longer, for example from 50M to 150M steps: run the same command with a
larger `total_steps`.

## What keeps the comparison fair

- Arms differ in three settings only (`ARMS` in `geonav/config.py`), and a test enforces it.
- With the same seed, every arm starts from the same policy weights and random numbers.
- Every teacher reads the same two things, the feature map and the policy's memory, and supervises
  the same number of frames. The memory is built from images and past actions only, so no teacher
  can read the robot's true position.
- The teacher loss is scaled so that its gradient at the feature map stays near half the PPO gradient
  (`aux_grad_ratio`). The losses have different units, so equal weights would not be equal pushes.
  The three parts of arm R get equal shares of that same total.
- The route teacher never says which action is best. That would be imitation learning.
- A report refuses to mix the two vision networks.
- Evaluation renders RGB only, refuses scenes that were used in training, and gives every policy
  the same episodes and the same random numbers.
- Wall sliding is off.

## Choices to know about

- **Small network:** early-fusion ResNet9 with a two-layer GRU, written from the description in
  [Monaci et al.](https://arxiv.org/abs/2507.01667). It is not their code, so do not expect their
  exact numbers.
- **DUNE network:** DUNE's features are computed once per image and stored, so the PPO epochs only run
  the trainable layers. Those layers are our design: two cross-attention blocks and one
  convolution. They are not from a published paper.
- **Depth (arm C)** uses the target and loss of
  [Desai and Lee](https://openaccess.thecvf.com/content/WACV2021/papers/Desai_Auxiliary_Tasks_for_Efficient_Learning_of_Point-Goal_Navigation_WACV_2021_paper.pdf):
  the central half of the view, 4 x 4 cells, eight depth classes. They supervise every frame and use
  a fixed loss weight of 1. Ours follows the same rules as the other teachers instead. The paper does
  not list its bin edges, so `DEPTH_EDGES` in `geonav/geometry.py` is our choice.
- **Reachable floor (arm N)** is a map of 8 x 8 cells of 0.5 m in front of the robot. A cell counts if
  its centre is floor within a 6 m walk (`reach_walk`), whether or not the camera sees it. The size
  and the 6 m are our choices.
- **Walking distance (arm H)** uses Desai and Lee's loss, but not their input. Their agent is told
  where the goal is. Ours only sees a photo of it.
- **PPO settings** (32 environments, 64 steps, learning rate 2.5e-4) are common Habitat defaults,
  not values tuned for this task.
- **Short training:** goals start at up to 3 m and reach 10 m after 30% of training.
- **Time limit:** an episode that hits 1000 steps counts as ended, as in Habitat's own PPO.
- **VGGT** sees the current view and the goal together at 224 x 224. Set `vggt_pair=false` to show
  it the current view only. Its weights have
  [their own licence](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt).
- **Cost:** arms B, C, R and F also render depth, arms N, R and F ask for walking
  distances, and arm D also runs VGGT. Steps are equal across arms, but
  hours are not. `log.jsonl` records both, so report both.

## Tests

```bash
python -m pytest tests
```

They run without a GPU, using real habitat-sim on small generated rooms. VGGT's and DUNE's
real code are tested with random weights. The GPU, the trained VGGT weights and real scans are not
covered.
