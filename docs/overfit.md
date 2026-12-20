# Isolated 75-Short/25-Long overfit test

This diagnostic deterministically selects 75 Short and 25 Long originals from
the production training split. Every selected source group is distinct. It
does **not** copy or modify MP4, caption, latent or text-cache files. Instead,
`prepare` writes a content-addressed manifest containing the selected IDs and
their file snapshots, plus generated Stage 1 and Stage 2 configs under one
new experiment directory. A later file change is rejected by `check` and by
the training index.

Three selected Short originals are reused as a fixed validation set. They are
not held out from training, so every reported validation metric and rendered
video measures memorization only. Do not compare it with production held-out
quality or publish it as a generalization result.

## Prepare and inspect

Run `prepare` once from the repository root. It refuses to overwrite an
existing experiment directory. `check` verifies the manifest digest, current
file snapshots, membership, distinct groups, generated configs and the Stage
1/Stage 2 agreement.

```bash
python -m training.overfit prepare --experiment outputs/overfit75_25
python -m training.overfit check --experiment outputs/overfit75_25
```

The generated configs use ten epochs, validation after every epoch, all three
fixed Short validation originals, per-epoch validation renders and separate
outputs under `outputs/overfit75_25/{stage1,stage2}`. Stage 1 retains three
draws for each Long original: 75 Short plus 75 Long draws, or 150 samples per
epoch. Stage 2 sets only its isolated `short_per_long` to 3.0: 75 Short plus
25 Long draws, or 100 samples per epoch. The production YAML files retain
their own dataset, sampling and output settings.

## Run and monitor

After `check`, the sequential launcher requires one free H100 on physical GPU
0 and a fresh experiment with no `status.json`, Stage 1 output or Stage 2
output. It runs Stage 1, verifies the complete finite telemetry, all epoch
checkpoints, validation renders and the true Best checkpoint, then initializes
Stage 2 from that Best and applies the same completion checks:

```bash
python -m training.sequence --experiment outputs/overfit75_25
```

The sequence command starts a new experiment flow; it has no `--resume`
option. It writes `status.json`, separate Stage 1/Stage 2 console logs and a
CPU/GPU resource snapshot every 15 seconds. No second watcher is needed. To
inspect the recorded progress without changing the run:

```bash
python -m training.monitor --experiment outputs/overfit75_25
```

The monitor summarizes supervisor state, `train.jsonl`, checkpoint, loss,
validation, render, gradient, Utility, timing, ETA and the recorded CPU/GPU
resource history. It is read-only in this form.

## Stage-specific checks and resume

The restricted entry point chooses the generated config and rejects attempts
to replace `--stage` or `--config`. It also rejects pool limits, foreign
resume paths, a foreign Stage 1 adapter and redirected output directories.

```bash
python -m training.overfit stage1 --experiment outputs/overfit75_25 --dry-run
# Run the Stage 2 check only after this experiment has a Stage 1 Best.
python -m training.overfit stage2 --experiment outputs/overfit75_25 --dry-run

python -m training.overfit stage1 --experiment outputs/overfit75_25 \
  --resume outputs/overfit75_25/stage1/last.safetensors
python -m training.overfit stage2 --experiment outputs/overfit75_25 \
  --resume outputs/overfit75_25/stage2/last.safetensors
```

Keep each `.safetensors` beside its matching `.pt`; resume restores the saved
optimizer, scheduler, cursor and RNG state. Stage 2 fresh initialization must
use `outputs/overfit75_25/stage1/best.safetensors`. Checkpoints, logs, rendered
validation videos, generated configs, the manifest and monitor output remain
inside `outputs/overfit75_25/`. None is a production checkpoint.
