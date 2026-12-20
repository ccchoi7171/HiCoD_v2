# Isolated 100-original overfit test

This diagnostic uses 80 Short and 20 Long originals selected deterministically
from the production training split. Every selected source group is distinct.
The same originals are used for validation, so its metrics measure memorization
and cannot be reported as held-out quality.

From the project root, run `prepare` once for a **new** experiment. It copies
each MP4, JSON, video cache and caption cache into the experiment's own
`dataset/` and `cache/` directories and refuses to overwrite an existing
directory. For a prepared experiment start with `check`.

```bash
python -m training.overfit prepare --experiment outputs/overfit100
python -m training.overfit check --experiment outputs/overfit100
```

The entry point checks the copies against `selection.json` and uses
`outputs/overfit100/configs/{stage1,stage2}.yaml`. It explicitly reuses the
100 training originals for validation. Stage 2 requires the Stage 1 Best
and its sibling `split.json` from the same experiment. Five epochs below
are an example budget. Decide the budget before starting Stage 1.

```bash
python -m training.overfit stage1 --experiment outputs/overfit100 --dry-run
python -m training.overfit stage1 --experiment outputs/overfit100 --epochs 5
python -m training.overfit stage1 --experiment outputs/overfit100 --validate \
  --resume outputs/overfit100/stage1/best.safetensors

python -m training.overfit stage2 --experiment outputs/overfit100 --dry-run
python -m training.overfit stage2 --experiment outputs/overfit100 --epochs 5
python -m training.overfit stage2 --experiment outputs/overfit100 --validate \
  --resume outputs/overfit100/stage2/best.safetensors
```

Stage 1 uses its production sampling policy, resulting in 80 Short and 60 Long
draws per epoch because every Long original has three draws. Only the isolated
Stage 2 config sets `short_per_long: 4.0` to visit all 80 Short and 20 Long
originals each epoch. The production setting stays at 0.25. Both use the same
Stage 2 Best score with Short weight 0.2 and Long weight 0.8.

Checkpoints and logs stay under `outputs/overfit100/{stage1,stage2}`. For an
interrupted run, pass `--resume outputs/overfit100/stage1/last.safetensors`
or the corresponding Stage 2 path with the original epoch budget. Keep the
matching `.pt` file and preserve modification times if moving a prepared run.
