# HiCoD V2 Stage 2

[Stage 2](../configs/stage2.yaml) starts from the matching Stage 1 mixed-rank
adapter. The [V2 report](v2.md) records default choices and measured limits.
The original V1 repository preserves the Utility training implementation.
This checkout supports V1 inference, including a pooling-only control.

## Inputs and sampling

Use the [same four directories and original-video split as Stage 1](training.md#datasets).
The [runner](../training/stage2/runner.py) compares held-out file identities
recorded in the Stage 1 adapter when available. For a fresh training run keep
the Stage 1 `split.json` beside the adapter. It records the train and test
memberships as well. Keep file modification times when migrating.
All CLI paths are relative to the HiCoD root.

Each epoch visits all eligible Long originals once and samples 0.25 Short
originals per Long, rounded half up. Each draw packs 16 chronological Active
latents. A Short clip has 16 dense positions and no external Memory. Long
stride is uniform over feasible even integers from 2 through 16. The
16-Active training window owns only observations between adjacent Active
frames. The source stride controls physical distances, pooling and coverage.
The shared schedule supplies local denoising ages. Non-dyadic strides are
temporal augmentation.

The scheduled mode has probability 0.8. A Long sample uses a full internal
window of a virtual hierarchical video. The time since the last insertion
is smaller than both the insertion interval and the waiting threshold.
Short scheduled samples use a depth-zero window, including final refinement.
The other modes draw one shared sigma (0.1) or independent sigmas (0.1).
The sampling log records source IDs, replay coordinates, stride, step,
sigmas and the frames that move. The timeline is an FM training condition.
No training rollout is needed.

## One forward and backward

The frozen VAE encodes observed RGB crops with causal history. The
[packer](../hicod/memory.py) pools each unique reference at its original
distance using `2 ** ((distance - 1) // 3)`. The shared midpoint of a gap
occupies one range in a window. Full Memory is the default. Optional
`memory: sparse` retains the previous selection algorithm.

The [DiT](../hicod/dit.py) sends only Active tokens through the transformer
blocks. A frozen patch projection maps the packed observation bank once.
Each selected block uses the frozen base key and value projections plus
trainable rank-32 residual adapters. The initial adapter residual is zero.
A fixed configurable factor of 0.05 scales the value path before attention.
There is no Memory query, FFN or state update. Each Active query uses all
Active keys in one softmax and its permitted Memory keys in a separate
softmax. The [attention code](../hicod/attention.py) gathers contiguous
ranges by view where possible. No dense permission matrix is needed.
Empty rows contribute zero. A window with no Memory takes native attention.

Each [CAFN](../hicod/fusion.py) consumes log1p of the farthest permitted
latent distance on each side, three sigmas and left/right validity flags.
The nearest Active neighbors are those available inside the joint window.
A 7 → 32 → 1 MLP and Softplus produce a scalar per Active. Initializing the
last weight to zero and its bias to inverse Softplus of 0.5 gives a uniform
initial gate. The sum `O_A + gate * O_M` is accumulated in FP32, cast back
to the model dtype and passed through the native LTX gates and projection.

One masked flow-matching loss updates K/V adapters, CAFN and optionally
Active LoRA. Paused frames stay visible as joint context. By default only
moving, generated cells contribute targets. Positive-sigma paused targets
can be enabled with `training.waiting_loss: include`. Zero-sigma targets are
always excluded. Training has one DiT prediction and one backward per
sample, with non-reentrant block recomputation for gradient checkpointing.

## Checks and execution

Run from the repository root with the LTX environment activated.

```bash
python train.py --stage stage2 --check-data
python train.py --stage stage2 --simulate 4000
python train.py --stage stage2 --dry-run --stage1-adapter outputs/v2/stage1/best.safetensors
python -m inference.budget --frames 2880 --canvas 1024 576 --observation 576 576
```

The dry run checks one training original per subset without updating the
optimizer. Use `--allow-random-init` only with `--dry-run` or `--validate`
to verify a setup before a Stage 1 adapter exists.

### Training

Use one process on one GPU. The default serial batch is one. AdamW
accumulates four draws and averages a partial group by its actual size.
The LoRA rate is 1e−5 and the K/V plus CAFN rate is 1e−4. Both stay constant
by default. Weight decay is 0.01 and global norm clipping is 1. A numeric
`--min-learning-rate` decays the LoRA group linearly. Production uses five
epochs. See [shared CLI options](training.md#shared-command-line-overrides).

```bash
python train.py --stage stage2 --config configs/stage2.yaml --stage1-adapter outputs/v2/stage1/best.safetensors
```

`--no-train-lora` freezes Active LoRA and sets the effective training Short
count to zero because Short draws have no gradient path to the new modules.
Use a separate `--output-dir` for each experiment. Profiled draws log
`group_grad_norms`, `fusion_signals` and per-block diagnostics.
`fusion_first_update` records the first step that actually updates Memory.

### Checkpoints and resume

Save at the first completed optimizer update crossing each multiple of 5,000
actual training samples. The counter continues across epoch boundaries. The
number in `sample_000005001.safetensors`, for example, is the actual count.
Every periodic and epoch-end save refreshes `last`. Each epoch retains an
`epoch_NNN` pair before scheduled validation. The evaluator scores every
held-out video and refreshes `best` before optional video generation when
`score = 0.2 × mean_short_FM + 0.8 × mean_long_FM` decreases. The 230 individual
video records are in `samples` on the validation line in `train.jsonl`.
The unweighted mean remains in `fm`. Both sources are required to compute
a score. An explicit partial validation with a missing source reports null.
The paired `.pt` contains the matching run ID, optimizer, scheduler, RNG,
cursor, split fingerprint and history through the previous evaluation.
Keep it with its adapter and the matching
`validation/epoch_NNN/metrics.json` for resume. The runner merges the new
score by checkpoint ID and completes pending validation or rendering
before the next training update.
Use an empty output subdirectory to branch from a different checkpoint.

```bash
python train.py --stage stage2 --resume outputs/v2/stage2/last.safetensors
python train.py --stage stage2 --validate --resume outputs/v2/stage2/best.safetensors
```

Validation reports FM on the generated moving area, Short/Long scores,
frame diagnostics for old/new and moving/paused positions, and noise bins.
By default a second, frozen validation prediction measures identical-input
Memory ON/OFF FM and velocity deltas for every Memory-bearing sample.
`--no-memory-ablation` skips the extra pass. `--diagnose` forces it.
These controls have no effect on checkpoint scoring. The three-Short
overfit validation uses its original Short-only score.

## Ablations

Use the same input, seed and prompt for all inference controls. A V1
checkpoint supplies its legacy clock. `compression_only` changes only the
spatial kernel. A V2 checkpoint owns its fusion architecture. During V2
inference, K and W can vary, and `off` bypasses the Memory path.

```bash
for policy in v1 compression_only; do
  python infer.py --pipeline hierarchical --checkpoint outputs/overfit75_25/stage2/best.safetensors \
    --input inputs/sample.mp4 --memory-policy "$policy" --output "outputs/$policy.mp4"
done
for policy in v2 off; do
  python infer.py --pipeline hierarchical --checkpoint outputs/v2/stage2/best.safetensors \
    --input inputs/sample.mp4 --memory-policy "$policy" --insertion-interval 8 --waiting-step 24 \
    --output "outputs/$policy.mp4"
done
```

The following commands train distinct constant, full, coverage-free and
noise-free gates. Choose one mode per run. Keep the same mode and LoRA
policy when resuming or validating. A constant gate is a learned scalar
per block. The masked-input CAFN ablations zero only the selected feature
family, keeping width and parameter count fixed.

```bash
mode=cafn  # constant, cafn, no_coverage, no_noise
python train.py --stage stage2 --stage1-adapter outputs/v2/stage1/best.safetensors \
  --fusion-mode "$mode" --output-dir "outputs/v2/ablation/$mode"
python train.py --stage stage2 --fusion-mode "$mode" --validate --diagnose \
  --resume "outputs/v2/ablation/$mode/best.safetensors"
```
