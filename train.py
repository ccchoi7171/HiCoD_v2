"""Train the baseline, sparse mixed-noise Stage 1 or HiCoD Stage 2 with reference utility."""

import argparse

import yaml

from models.ltx import project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=("baseline", "stage1", "stage2"), default="baseline")
    parser.add_argument("--config", help="Project-relative YAML. Defaults to the selected stage's configuration")
    parser.add_argument("--resume", help="Project-relative .safetensors (training also requires paired .pt)")
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    for key in ("gradient-accumulation-steps", "seed"):
        parser.add_argument("--" + key, type=int)
    baseline = parser.add_argument_group("baseline")
    baseline.add_argument("--save-every", type=int, help="Optimizer steps between baseline saves")
    for key in ("checkpoint", "log", "validation-root"):
        baseline.add_argument("--" + key)
    baseline.add_argument("--dataset", choices=("121f", "longvideos"))
    for key in ("long-window", "steps", "validate-every"):
        baseline.add_argument("--" + key, type=int)
    joint = parser.add_argument_group("Stage 1 and Stage 2")
    action = joint.add_mutually_exclusive_group()
    action.add_argument("--check-data", action="store_true", help="Audit files and source splits without a model")
    action.add_argument("--simulate", type=int, metavar="N", help="Simulate N samples on CPU without data or weights")
    action.add_argument("--dry-run", action="store_true", help="Backward per probe without an optimizer or writes")
    action.add_argument("--validate", action="store_true", help="Fixed held-out inputs, no optimizer or writes")
    joint.add_argument("--allow-partial", action="store_true", help="Use complete quartets only during verification")
    joint.add_argument("--staging", action="store_true", help="Read-only staging data, requires --allow-partial")
    joint.add_argument("--sample", action="append", metavar="SUBSET/ID", help="Limit partial verification to named IDs")
    joint.add_argument("--diagnose", action="store_true", help="Validation only, run one controlled comparison")
    joint.add_argument("--epochs", type=int)
    joint.add_argument("--min-learning-rate", type=float)
    joint.add_argument("--save-every-samples", type=int, help="Cumulative training samples between saves")
    joint.add_argument("--validate-every-epochs", type=int)
    joint.add_argument("--validation-limit", type=int, help="Maximum fixed originals per subset, 0 uses all")
    joint.add_argument("--short-limit", type=int, help="Maximum Short training originals, 0 uses all")
    joint.add_argument("--long-limit", type=int, help="Maximum Long training originals, 0 uses all")
    joint.add_argument("--output-dir", help="Project-relative run directory")
    joint.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction, help="Enable or disable DiT checkpointing"
    )
    for family in ("lora", "self", "cross", "adaln", "ffn"):
        joint.add_argument(f"--{family}-rank", type=int)
        joint.add_argument(f"--{family}-alpha", type=int)
    joint.add_argument("--lora-dropout", type=float)
    stage1 = parser.add_argument_group("Stage 1")
    stage1.add_argument("--inference-steps", type=int, help="Validation only, run sparse Euler from pure noise")
    for key in ("active-count", "long-repeats", "long-min-stride"):
        stage1.add_argument("--" + key, type=int)
    stage2 = parser.add_argument_group("Stage 2")
    stage2.add_argument(
        "--contrast",
        choices=("zero", "shuffle", "summary", "full", "gradient", "perturb", "new_observed", "new_generated"),
        help="Select one --validate --diagnose control, keeping the normal prediction fixed",
    )
    stage2.add_argument("--stage1-adapter", help="Stage 1 .safetensors for a fresh Stage 2 run")
    stage2.add_argument("--utility-learning-rate", type=float)
    stage2.add_argument("--short-per-long", type=float)
    stage2.add_argument("--allow-random-init", action="store_true", help="Verification only, initialize a fresh LoRA")
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    default = "train" if stage == "baseline" else stage
    path = args.pop("config") or f"configs/{default}.yaml"
    config = yaml.safe_load(project_path(path).read_text())
    if not isinstance(config, dict) or config.get("stage", "baseline") != stage:
        parser.error("Choose the matching --stage and --config together")
    for group, allowed in (
        (baseline, {"baseline"}),
        (stage1, {"stage1"}),
        (stage2, {"stage2"}),
        (joint, {"stage1", "stage2"}),
    ):
        if stage in allowed:
            continue
        for option in group._group_actions:
            value = args.pop(option.dest)
            if value is not None and value is not False:
                parser.error(f"{option.option_strings[0]} is for {group.title} only")
    if stage == "baseline":
        from training.trainer import train

        config.update({key: value for key, value in args.items() if value is not None})
        train(config)
        return

    flags = {k: args.pop(k) for k in ("check_data", "dry_run", "validate", "staging", "allow_partial", "diagnose")}
    flags["selected"] = args.pop("sample")
    flags["simulate_count"] = args.pop("simulate")
    minimum = args.pop("min_learning_rate")
    if minimum is not None:
        args["final_learning_rate"] = minimum
    lora = config["lora"]
    for family in ("lora", "self", "cross", "adaln", "ffn"):
        for quantity in ("rank", "alpha"):
            value = args.pop(f"{family}_{quantity}")
            if value is not None:
                lora[quantity if family == "lora" else f"{family}_{quantity}"] = value
    dropout = args.pop("lora_dropout")
    if dropout is not None:
        lora["dropout"] = dropout
    if stage == "stage1":
        from training.stage1.runner import run as run_stage1

        steps = args.pop("inference_steps")
        if steps is not None and (steps < 1 or not flags["validate"]):
            parser.error("--inference-steps requires --validate and a positive count")
        flags["inference_steps"] = steps or 0
    else:
        contrast = args.pop("contrast")
        if contrast:
            if not (flags["validate"] and flags["diagnose"]):
                parser.error("--contrast requires --validate --diagnose")
            config["validation"]["contrast"] = contrast
        flags["allow_random_init"] = args.pop("allow_random_init")
        ratio = args.pop("short_per_long")
        if ratio is not None:
            config["sampling"]["short_per_long"] = ratio
        if args["resume"] is not None:
            if args["stage1_adapter"] is not None:
                parser.error("Choose --resume or --stage1-adapter, not both")
            config["stage1_adapter"] = None
    config.update({key: value for key, value in args.items() if value is not None})
    if stage == "stage1":
        run_stage1(config, **flags)
    else:
        from training.stage2.runner import run as run_stage2

        run_stage2(config, **flags)


if __name__ == "__main__":
    main()
