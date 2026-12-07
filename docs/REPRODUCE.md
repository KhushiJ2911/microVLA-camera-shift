# Reproduce the LIBERO-Spatial camera-shift experiment

This experiment tests whether co-training on human egocentric video (or on multi-view re-renders of the robot's own demos) improves robustness to a camera shift.

## Setup

Use Python 3.12 and run the commands from the repository root. The model and benchmark helpers are vendored from microVLA under the [MIT license](../LICENSE). Training runs use Modal L4 GPUs. Gate 0, the aux builds, calibration and paired evaluation use Modal CPU workers.

```bash
uv sync --python 3.12
source .venv/bin/activate
modal setup
```

The scripts use `runs/libero_cache_128` for the demo cache and `runs/cotrain` for experiment outputs. Set `MICROVLA_DEMO_CACHE` or `RUN_ROOT` to use a different location. The stage scripts accept an optional `SPEND_CAP` in cumulative metered USD, passed as `--spend-cap`. The guard accounts for in-flight reservations and completed receipts awaiting billing. Configure `MICROVLA_SPEND_LEDGER` for a separate ledger per billing workspace. The default ledger is under `${XDG_STATE_HOME:-$HOME/.local/state}/microvla-camera-shift/`. W&B is disabled in the scripts by default. To enable it, set `WANDB_MODE=online` and configure an `api.wandb.ai` credential in `~/.netrc`.

## Inputs

| Input | Used by | Download |
| --- | --- | --- |
| LeRobot-format LIBERO parquet dataset | 128 px demo cache | The cache script streams [HuggingFaceVLA/libero at revision 8695891](https://huggingface.co/datasets/HuggingFaceVLA/libero/tree/86958911c0f959db2bbbdb107eb3e17c5f9c798e) one parquet file at a time. The completed cache has 432 Spatial demonstrations, 52,970 frames and about 5.2 GB of memmaps. |
| Raw LIBERO-Spatial HDF5 demonstrations with recorded simulator states | Gate 0 and B/V re-renders | Workers try the [LIBERO release ZIP](https://utexas.box.com/shared/static/04k94hyizn4huhbv5sz4ev9p2h1p6s7f.zip) and fall back to the [LIBERO HDF5 mirror](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) at revision `97773100c1474cd0d686ebd173cc0e4fd5442466`. The recorded runs used the mirror after the ZIP returned 404. |
| EgoDex test split | E only | The worker range-reads [Apple's 16 GB test.zip](https://ml-site.cdn-apple.com/datasets/egodex/test.zip) and falls back to downloading it on ephemeral disk. The [EgoDex license](https://github.com/apple-aiml-research/ml-egodex#license) is CC BY-NC-ND 4.0. Keep downloaded data and generated packs private. |
| LIBERO runtime assets and SigLIP | CPU simulator and GPU distillation images | The images fetch [lerobot/libero-assets](https://huggingface.co/datasets/lerobot/libero-assets) at revision `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6` and [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224). |

## Stage commands

```bash
scripts/prepare_cache.sh
scripts/gate0.sh
scripts/build_pack.sh B
scripts/build_pack.sh V
scripts/build_pack.sh E
```

Gate 0 matches cached and raw trajectories by command, restores the recorded state in the evaluator task model, and checks RGB alignment and gripper response. It writes `runs/cotrain/aux/gate0.json` and matching render strips. The recorded successful replay found 432 unambiguous matches and an offset of zero. Agentview median PSNR was 25.7, 25.2 and 26.8 dB for the drawer, stove and pick samples. The gripper followed 23 of 24 events. The B and V builders check the Gate 0 result and cache fingerprint before rendering.

B re-renders 112 trajectories outside the K30 training set and was run for seeds 0 and 1. V re-renders 112 matched trajectories sampled from the K30 set. Both use the same camera draws per matched pair and exclude lateral agentview offsets within 2 cm of the +6.1 cm test shift. E targets the recorded 13,506-frame slice, with right-wrist world motion at 10 Hz and 128 px. B and V share motion normalization fitted on replayed K30 motion. E fits its own wrist-motion normalization.

The staged commands below run one confirmation seed.

```bash
scripts/distill_seed.sh 2
scripts/train_arm.sh 2 A
scripts/train_arm.sh 2 V
scripts/train_arm.sh 2 E
scripts/eval_seed.sh 2
```

Run the full block with `seed_lane.sh`, which runs one distillation per seed, forks the fits in parallel, then evaluates that seed. Use either the staged commands or the lane for a seed. The lane resumes at completed artifacts and retries spend-cap refusals when a cap is set.

```bash
for seed in 0 1 2 3 4 5; do
    scripts/seed_lane.sh "$seed" || break
done
```

Each lane selects 30 robot demonstrations per task with demo seed 0 and fits frozen robot normalization on those rows. SigLIP distillation uses 3,000 steps and batch size 32. Action training uses 10,000 masked flow-matching steps, batch size 64, learning rate `3e-4`, EMA `0.999`, and colour jitter. A uses 64 robot rows. B, V and E use 48 robot rows and 16 aux rows with source and missing-input embeddings. The action fits start from their lane's distillation checkpoint.

## Evaluation and analysis

The locked test uses 220-step episodes. The shifted condition moves agentview 0.061 m along its right axis and leaves the wrist camera at its native pose. Seeds 0 and 1 evaluate B, A, V and E on 40 shifted starts per task. Seeds 2–5 evaluate A, V and E on the first 20 shifted starts per task from that same lock. All seeds use the first 10 starts per task at the native camera. Each start's arms and views run on the same CPU worker. The evaluator verifies settled poses and wrist images across views and compares image and observation hashes within a view.

The discovery shift was chosen using seed 0 arm A on benchmark starts 10–19 before evaluating the aux arms. The two selection evaluations can be replayed after training A.

```bash
dir="${RUN_ROOT:-runs/cotrain}/gate1-seed0"
python evaluate.py --backend modal --policy "tiny:$dir/A/latest.pt" \
    --tasks 0-9 --inits bench:10-19 --max-steps 220 \
    --camera-shifts native 0.122,0,0 --shard-size 10 --max-containers 8 \
    --group cotrain --wandb disabled --out "$dir/dev"
python evaluate.py --backend modal --policy "tiny:$dir/A/latest.pt" \
    --tasks 0-9 --inits bench:10-19 --max-steps 220 \
    --camera-shifts 0.03,0,0 0.061,0,0 --shard-size 10 --max-containers 8 \
    --group cotrain --wandb disabled --out "$dir/dev-shiftcal"

python calibrate_camera.py --backend modal --tasks 0 --inits bench:0 \
    --resolution 128 --out "${RUN_ROOT:-runs/cotrain}/camera-calibration"
```

Use the two supplied locks for the reported experiment. Their ordered jobs, reset seeds and noise seeds match the original locks. The published files use opaque receipt keys in place of private source paths. Each file carries its original digest as `recorded_sha256` and a recomputed digest as `sha256`. The public subset links to the public full lock. `lock_camera_starts.py` checks the public digest and supports generating fresh locks for new runs.

```bash
scripts/analyze.sh
scripts/analyze.sh --confirm-only
scripts/analyze.sh --runs "${RUN_ROOT:-runs/cotrain}"
```

The first command analyzes the published results and prints the full discovery counts. `--confirm-only` prints the original confirmation output byte for byte. `--runs` reads freshly evaluated results. The supplied gzip archives contain 2,000 episodes per discovery seed and 900 per confirmation seed. All include task, start, arm, camera, outcome, length and settled hashes. The per-seed JSON summaries preserve the original aggregation.

## Historical Modal costs

These are observed costs from the experiment. Worker log estimates cover the recorded work and differ from cumulative workspace metering.

| Item | Historical cost |
| --- | ---: |
| Successful Gate 0 worker, including estimated egress | $0.012 |
| B worker, including estimated egress | $0.106 |
| V worker, including estimated egress | $0.086 |
| E worker, including estimated egress | $0.027 |
| Distill, per confirmation seed | $0.063–$0.073 estimated compute |
| Action fit, per confirmation arm and seed | $0.654–$0.679 estimated compute, about $0.84 per guard receipt |
| 900-episode evaluation, per confirmation seed | $0.431–$0.460 estimated compute |
| Discovery block, cumulative workspace meter | $14.15 → $25.71, an increase of $11.56 |
| Confirmation block, cumulative workspace meter | $25.71 → $37.14, an increase of $11.43 |

The confirmation block stopped at four new seeds because the projected six-seed cost exceeded the $45 admission cap once reservations were included. The change was recorded before any new-seed evaluation result was available.

## CPU tests

```bash
python -m pytest -q
```

