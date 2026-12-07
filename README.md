# microVLA-camera-shift

A small-scale study, built on [microVLA](https://github.com/KhushiJ2911/microVLA), of a recent claim about VLA
post-training: co-training a robot policy on human egocentric video makes it more robust when the camera moves,
without changing success at the training view.

Here, the same question is asked of a ~10M-parameter π0.5-style model trained from scratch on LIBERO-Spatial,
using public data only. Three ways of training are compared, on the same robot demonstrations:

| Arm | Training data per batch |
| --- | --- |
| **A** robot-only | 64 robot rows (30 demos per task, 300 total) |
| **V** + multi-view re-renders | 48 robot rows + 16 rows of the *same* robot demos re-rendered from random camera poses, motion labels only |
| **E** + human video | 48 robot rows + 16 rows of [EgoDex](https://github.com/apple-aiml-research/ml-egodex) (Apple's egocentric human video), right-wrist motion labels |

V adds no new behaviour, only new viewpoints. It separates "seeing more viewpoints" from "learning from human
actions".

The test moves the main camera 6.1 cm sideways (the wrist camera is untouched). Native, +6.1 cm and +12.2 cm:

![camera shift](assets/camera_shift.png)

The +6.1 cm shift was chosen before any co-trained arm was evaluated, from the robot-only model alone (success 93%
native, 92% at 3 cm, 66% at 6.1 cm, 2% at 12.2 cm). V's training cameras exclude a ±2 cm band around the test pose.

## Results

![results](assets/results.png)

Success at +6.1 cm, 200 locked test starts per arm and seed (20 per task), and at the native camera (100 starts):

| Seed | A shift | V shift | E shift | A native | V native | E native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (discovery) | 65.5 | 78.5 | 68.0 | 90 | 91 | 89 |
| 1 (discovery) | 83.0 | 88.0 | 65.0 | 88 | 90 | 89 |
| 2 | 85.0 | 89.5 | 74.0 | 87 | 95 | 92 |
| 3 | 78.0 | 85.5 | 73.5 | 88 | 94 | 85 |
| 4 | 78.5 | 83.5 | 77.5 | 91 | 89 | 81 |
| 5 | 72.0 | 88.5 | 75.0 | 89 | 95 | 94 |

Seeds 0–1 came first, and V was singled out after seeing them. Seeds 2–5 were then run as a confirmation, with the
test starts, the analysis and the decision rule committed before any result existed.

**Confirmation (seeds 2–5), paired by seed and start:**

- **V − A at +6.1 cm: +8.4 points, 95% CI [−0.5, +17.2].** V beat A in all four seeds (+4.5, +7.5, +5.0, +16.5),
  but by the pre-registered rule (CI above 0) the result is **inconclusive**.
- V − A at the native camera: +4.5 [−2.6, +11.6]. Part of V's gain is not specific to the moved camera; the
  camera-specific part (shift minus native) is +3.9 [−5.9, +13.7].
- **E − A at +6.1 cm: −3.4 points, 95% CI [−12.8, +6.1].** Human video did not help.

Over all six seeds, V beat A every time (+8.6 points on average), but seeds 0–1 cannot count as confirmation.

## What this does and doesn't show

- Re-rendering the robot's own demos from more viewpoints consistently helped at the moved camera, but at this
  scale it is not established that the gain is about the camera rather than a general improvement.
- EgoDex co-training did not help here. Reported gains for this idea come from fine-tuning a large pretrained
  π0.5 with very few robot demos; this repo trains a 10M model from scratch with 30 per task on
  LIBERO-Spatial. A small from-scratch model may simply be unable to use human video.
- Training-seed variance is as large as the effects. Robot-only success at the moved camera ranged from 65.5% to
  85% across seeds of the same recipe: any comparison of this kind needs several paired training seeds.

## Method

- **Model and recipe** (from microVLA): SigLIP-distilled ViT + flow-matching action expert, 128 px images,
  3k distillation steps (batch 32), then 10k flow-matching steps (batch 64), lr 3e-4, EMA 0.999, colour jitter. One
  distillation per training seed, shared by all arms of that seed. Robot normalization is fitted on the 300 robot
  demos and frozen.
- **Mixture**: a learned source embedding (zero-initialised) and missing-input embeddings for the absent wrist
  image and robot state; the flow loss masks unlabeled action coordinates (the gripper) in both target and input.
  Each auxiliary source keeps its own action normalization.
- **V**: raw LIBERO demos replayed from recorded simulator states (a replay check matched all 432 demos to the
  training cache; re-rendered frames match it at 25–27 dB PSNR), one random agentview pose per trajectory, end-effector motion labels.
- **E**: EgoDex test-split slice of tabletop tasks, 10 Hz, 128 px, right-wrist motion in a gravity-aligned frame,
  frame-matched to the re-render packs (13.5k frames).
- **Evaluation**: fresh LIBERO-Spatial starts never used for training or tuning, locked to a file with a hash.
  All arms of a seed run each start on the same worker, and image and pose hashes are checked to be identical across
  arms. Primary analysis: per-seed task-stratified difference, mean over seeds with a paired t interval.

## How to run

Everything heavy runs on [Modal](https://modal.com): L4 GPUs for training and CPU workers for the simulator.
Real cost of the whole study was about $23 (six seeds; about $2.85 per seed for three arms, evaluation included).
Exact commands per stage, data downloads and costs are in [docs/REPRODUCE.md](docs/REPRODUCE.md).

```bash
git clone https://github.com/KhushiJ2911/microVLA-camera-shift.git && cd microVLA-camera-shift
uv sync --python 3.12 && source .venv/bin/activate
python analyze.py                 # reproduces every number above from results/
python -m pytest -q               # CPU tests, no simulator or GPU needed
```

`results/` holds every evaluated episode (7,600, with pairing hashes) and both start locks.

## Licenses

Code: MIT. EgoDex is CC BY-NC-ND 4.0: this repo contains no EgoDex data or anything derived from it, and models
trained on it are not distributed.
