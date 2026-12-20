# Stage 2 joint Utility training

[Stage 2](../configs/stage2.yaml) continues the Stage 1 LoRA on the frozen
LTX-2.5 video backbone. A small predictor estimates the local value of adding
logit mass to a permitted reference. The same attention pass uses that value
for denoising and supplies its supervision.

## Inputs and sampling

Use the [same four directories and original-video split as Stage 1](training.md#datasets).
The [runner](../training/stage2/runner.py) compares held-out file identities
recorded in the Stage 1 adapter when available. For a fresh training run keep
the Stage 1 `split.json` beside the adapter. It records the train and test
memberships as well. Keep file modification times when migrating.
All CLI paths are relative to the HiCoD root.

- Each epoch uses every eligible Long MP4 once. Clips with the same original
  source ID always stay in the same split. Shuffle a fixed pool of Short
  originals and rotate through it, wrapping only after exhaustion. The Short
  count is 0.25 times the Long count rounded half up, capped at the available
  Short pool. Shuffle the selected originals together each epoch.
- The [sampler](../training/stage2/sampling.py) packs 16 Active latents.
  A 121-frame Short uses IDs 0 through 15, no Memory and FM only. For a Long
  with T unpadded latents, choose a uniform even stride s from 2 through
  min(16, floor((T−1)/15)) and a uniform start in [0,T−1−15s].
  This training cap also applies to fixed validation draws. The inference
  schedule can still use larger strides.
- Choose the new parity independently. The eight new positions share q,
  uniform inside (0,1) with probability 0.8 and exactly 1 with probability 0.2.
  Each old position independently uses rᵢ q for an open-uniform rᵢ. The FP32
  table reserves zero for observed and Memory tokens. Gaussian noise is
  independent across positions. The prompt uses the inference preset's
  text AdaLN sigma, 0.5. Inference steps and depths never set training noise.
- Both phases use the Stage 1 spatial-mask distribution on the 768 canvas.
  All 16 Active frames share the same observed RGB crop. The generated area
  spans 25–75%. Training resamples each epoch. Validation fixes the draw
  by original ID and seed, disables caption dropout and uses epoch −1.

### Selective Memory and local time

For each side of each Active, select the nearest available inactive, a
uniform random observation strictly between nearest and midpoint if possible,
and the next insertion midpoint. An exact midpoint is shared by its owners.
Deduplicate before reading RGB and reuse the same reference map for packing.
Current new Active frames and future midpoints are disjoint.

[Data loading](../training/stage2/active.py) maps the CPU GT cache and gathers
16 slices before checking finite values or transferring GT. Channel-major
storage, OS page size and readahead affect physical I/O. For observed inputs,
[the crop encoder](../training/observation.py) decodes the union of causal
intervals on the original frame grid. It keeps only observed RGB. Intervals
can merge into a long contiguous span. VAE invocations are bounded to 337
frames including up to 27 latent steps of history. Context can overlap across
invocations. MP4 keyframe seeks may also decode extra frames. Targets never
supply the observed tokens.

[Memory pooling](../hicod/memory.py) uses the original latent distance.
Distances 1, 2–3, 4–7, 8–15 and 16–31 select kernel widths 2, 4, 8, 16 and
32 respectively. Windows use local Active ranks 0 through K−1. At stride 16,
an observation 4 positions after the first Active has rank 0.25. Interpolate
the adjacent LTX time bounds to retain Stage 1's causal first cell. The
[inference schedule](architecture.md#hierarchical-inference) keeps variable
windows, full Memory, existing insertion steps, noise schedule and blending.

## One forward and backward

The [predictor](../hicod/utility.py) uses detached normalized Q, grouped K/V,
permitted Memory summaries, noise levels, signed distance, source type and
compression. Its output layer starts at zero. The same Memory also contributes
real K/V to [joint attention](../hicod/attention.py). The normal Q/K/V path
retains its FM gradients. The default predictor uses zero-based block 23,
width 32 and chunks of 128 queries. Source groups split observed and generated
tokens of each Active and give each Memory frame its own group.

Let N count valid generated-query/source-group pairs across all selected
blocks in one draw. Exclude disallowed sources, empty groups, observed queries
and padding. The count is independent of head count and chunking. For N > 0,
with sg denoting stop-gradient and β, λ and c all 1 by default,

```text
b = sg(β tanh u) + (2λc/N)(u − sg(u))
loss_train = loss_fm + (λ/N) Σ_valid u²
g = ∂loss_fm / ∂b at the applied bias
∂loss_train / ∂u = (2λ/N)(u + c g)
```

The predictor receives the same derivative as regression to sg(−c g).
The squared term alone is a surrogate. Its numeric value differs from target
MSE. The local gradient describes sensitivity at the applied bias. Measuring
the finite effect of removing or changing a reference requires an explicit
intervention. With N = 0, bypass Utility and train on masked FM alone.
Normal training uses a single DiT pass and one backward per sample, with
non-reentrant block recomputation for gradient checkpointing.

## Checks and execution

Run from the repository root with the LTX environment activated. These
checks create no optimizer and publish no training output.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
python train.py --stage stage2 --check-data
python train.py --stage stage2 --simulate 35000
python train.py --stage stage2 --dry-run --stage1-adapter outputs/stage1/best.safetensors
python -m unittest discover -s tests -p 'test_stage2*.py'
python tests/test_stage2.py
python tests/test_utility_math.py
python tests/test_utility_ltx.py
python tests/test_utility_signals.py
python -m unittest discover -s tests -p 'test_mixed_lora.py'
python -m unittest discover -s tests -p 'test_overfit.py'
```

The simulation uses synthetic lengths including boundary cases. The inventory
reports actual split counts and training budget. The default dry run checks one
training original per subset. For isolated verification without a trained
adapter, use `--allow-random-init` with `--dry-run` or `--validate` only.
The verification preset uses [mixed video LoRA](training.md#stage-1).
Training requires a matching Stage 1 adapter or a matching v3 resume pair.
Older scalar adapters remain usable for inference.

### Training

Use a single process on one GPU. Each forward processes one video in BF16.
The default serial batch is one; accumulate four and average the actual size
of the final partial group. AdamW uses 1e−5 for LoRA and 1e−4 for Utility,
weight decay 0.01 and a shared gradient norm cap of 1. With the default
`final_learning_rate: null`, both rates are constant. A numeric
`--min-learning-rate` linearly decays only the LoRA group over the configured
total optimizer updates; the Utility rate remains constant. The production
default is five epochs; the isolated overfit config uses ten. HiCoD validates
the Stage 1 targets, default rank and alpha, and both FFN overrides.

On the first optimizer update, `utility_first_update` records the predictor
norms, update norm, largest absolute change and number of changed parameters.
Profiled Long samples also include `utility_signals`. A backward hook records
the absolute local target at the applied bias and reverses the actual
accumulation divisor for that sample. The output and bias statistics include
the BF16 cast and its nonzero retention. The latter measures representability.
Assess the numerical effect on attention separately with matched Q/K/V.

```bash
python train.py --stage stage2 --config configs/stage2.yaml \
  --stage1-adapter outputs/stage1/best.safetensors
```

CLI values override the loaded YAML only when supplied. The common controls
and their pool, validation and scheduler semantics are listed in
[Shared command-line overrides](training.md#shared-command-line-overrides).
Use `--short-per-long` for the Stage 2 sampling ratio and
`--utility-learning-rate` for the separate Utility optimizer group. Do not
combine `--resume` with `--stage1-adapter`; resume restores the Stage 2 LoRA,
Utility, optimizer and scheduler state and does not accept a second
initialization source.

### Checkpoints and resume

Save at the first completed optimizer update crossing each multiple of 5,000
actual training samples. The counter continues across epoch boundaries. The
number in `sample_000005001.safetensors`, for example, is the actual count.
Every periodic and epoch-end save refreshes `last`. Each epoch end evaluates
every held-out video once and refreshes `best` when
`score = 0.2 × mean_short_FM + 0.8 × mean_long_FM` decreases. The 230 individual
video records are in `samples` on the validation line in `train.jsonl`.
The unweighted mean remains in `fm`. Both sources are required to compute
a score. An explicit partial validation with a missing source reports null.
The paired `.pt` contains the matching run ID, optimizer, scheduler, RNG,
cursor, split fingerprint and history. Keep it with its adapter for resume.
Use an empty output subdirectory to branch from a different checkpoint.

```bash
python train.py --stage stage2 --resume outputs/stage2/last.safetensors
python train.py --stage stage2 --validate --resume outputs/stage2/best.safetensors
```

Validation reports mean per-video FM, Short/Long, old/new and noise-bin
metrics, valid group counts, signed Utility and bias statistics by source
type, and the surrogate separately. Target MSE remains null in ordinary
validation. Only explicit diagnostic runs may evaluate additional controls
or differentiate a frozen pass at the applied bias. A named held-out subset
can bound the cost of diagnostic runs.

```bash
python train.py --stage stage2 --validate --resume outputs/stage2/best.safetensors \
  --diagnose --contrast gradient --allow-partial --sample "longvideos/${HELD_OUT_ID:?}"
python infer.py --pipeline hierarchical --checkpoint outputs/stage2/best.safetensors \
  --input inputs/sample.mp4 --output outputs/hicod_stage2.mp4
```

Other controls include `zero`, `shuffle`, `summary`, `full`, `perturb`,
`new_observed` and `new_generated`. A v3 adapter permits changing
`hierarchical.insertion_interval` for inference experiments. Version 1
correction and version 2 Utility adapters retain their legacy inference
contracts. Neither can resume joint training. Baseline cached-clip layout
helpers, v1 labels and correction tests remain isolated from the v3 runner.
