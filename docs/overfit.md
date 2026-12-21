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

The fixed Short clips check the Active path and checkpoint recovery. Only Long draws exercise Observation Memory.
Use separate held-out Long evaluations to estimate the value of CAFN.
Keep the original V1 experiment at `outputs/overfit75_25` untouched.

## Prepare and inspect

Run `prepare` once from the repository root. It refuses to overwrite an
existing experiment directory. `check` verifies the manifest digest, current
file snapshots, membership, distinct groups, generated configs and the Stage
1/Stage 2 agreement.

```bash
python -m training.overfit prepare --experiment outputs/v2_overfit75_25
python -m training.overfit check --experiment outputs/v2_overfit75_25
```

The generated configs use ten epochs, validation after every epoch, all three
fixed Short validation originals, per-epoch validation renders and separate
outputs under `outputs/v2_overfit75_25/{stage1,stage2}`. Stage 1 retains three
draws for each Long original: 75 Short plus 75 Long draws, or 150 samples per
epoch. Stage 2 sets only its isolated `short_per_long` to 3.0: 75 Short plus
25 Long draws, or 100 samples per epoch. The production YAML files retain
their own dataset, sampling and output settings.

## Run and monitor

The sequential launcher requires one free H100 on physical GPU 0. A fresh
run requires an experiment with no `status.json` or stage output. It verifies
finite telemetry, every epoch checkpoint, the outcome of each requested video
and the winning FM score before initializing Stage 2 from Stage 1 Best.

```bash
python -m training.sequence --experiment outputs/v2_overfit75_25
```

For an interrupted run with a matching `last` pair, resume explicitly from
the same experiment directory. The supervisor appends to the console log,
checks the frozen manifest and verifies Stage 1 again before Stage 2.

```bash
python -m training.sequence --experiment outputs/v2_overfit75_25 --resume \
  --render-on-error skip --render-timeout 600
```

The supervisor writes `status.json`, separate stage console logs and a
CPU/GPU resource snapshot every 15 seconds. Inspect progress with the
read-only monitor.

```bash
python -m training.monitor --experiment outputs/v2_overfit75_25
```

The monitor summarizes supervisor state, `train.jsonl`, checkpoint, loss,
validation, render, gradient, fusion, timing, ETA and the recorded CPU/GPU
resource history. It keeps the original logs and excludes superseded steps
from progress totals on resume.

## Checkpoints and video failures

After each epoch the trainer saves `epoch_NNN.safetensors` and `epoch_NNN.pt`,
then refreshes `last`. It scores all three fixed Short clips, updates `best`
if the FM loss improved, and records the score and run ID in
`validation/epoch_NNN/metrics.json` before generating MP4s. Baseline evaluation
precedes the first update. Keep the metrics file with its checkpoint pair.
On resume, unfinished FM evaluation runs before further training. A completed
FM evaluation with pending video output resumes at the render pass.

The trainer reuses the loaded DiT for denoising. A separate process decodes
each generated latent and writes the MP4. The default overfit policy
`--render-on-error skip` records an individual video failure, including a
decoder SIGBUS or timeout, and proceeds to the next fixed clip.
`--render-timeout` limits this child process to 600 seconds by default.
Use `--render-on-error stop` to interrupt on the first video failure.
Both options are available on the sequence and individual stage commands.
Training, checkpoint, FM evaluation, non-finite values and out-of-memory
errors remain fatal. A native crash in the trainer itself still requires
an explicit resume.

Each `validation/epoch_NNN/summary.json` lists successful `samples` and
`skipped` clips with their IDs and reasons. An unaccounted clip or a missing
MP4 for a reported success blocks the stage transition. The monitor reports
`renders.skipped_samples` separately. Render failures never change the
three-clip FM denominator or the training sample list.

## Stage-specific checks and resume

The restricted entry point chooses the generated config and rejects attempts
to replace `--stage` or `--config`. It also rejects pool limits, foreign
resume paths, a foreign Stage 1 adapter and redirected output directories.

```bash
python -m training.overfit stage1 --experiment outputs/v2_overfit75_25 --dry-run
# Run the Stage 2 check only after this experiment has a Stage 1 Best.
python -m training.overfit stage2 --experiment outputs/v2_overfit75_25 --dry-run

python -m training.overfit stage1 --experiment outputs/v2_overfit75_25 \
  --resume outputs/v2_overfit75_25/stage1/last.safetensors
python -m training.overfit stage2 --experiment outputs/v2_overfit75_25 \
  --resume outputs/v2_overfit75_25/stage2/last.safetensors
```

Keep each `.safetensors` beside its matching `.pt`; resume restores the saved
optimizer, scheduler, cursor and RNG state. Stage 2 fresh initialization must
use `outputs/v2_overfit75_25/stage1/best.safetensors`. Checkpoints, logs, rendered
validation videos, generated configs, the manifest and monitor output remain
inside `outputs/v2_overfit75_25/`. None is a production checkpoint.
