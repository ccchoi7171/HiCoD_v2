"""Run baseline or hierarchical HiCoD video outpainting."""

import argparse

import yaml

from inference.pipeline import run
from models.ltx import project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--pipeline", choices=("baseline", "hierarchical"))
    for key in ("input", "checkpoint", "output", "prompt", "negative-prompt", "device", "outpaint-direction"):
        parser.add_argument("--" + key)
    for key in ("frames", "fps", "canvas-width", "canvas-height", "seed", "denoising-steps"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--observation-position", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--observation-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--insertion-interval", type=int, help="Denoising steps between hierarchical insertions")
    parser.add_argument(
        "--waiting-step", type=int, dest="waiting_override", help="V2 pause after this many local steps"
    )
    parser.add_argument(
        "--memory-policy",
        choices=("auto", "v1", "compression_only", "v2", "off"),
        help="Use the checkpoint's architecture, change V1 pooling only, or bypass Memory",
    )
    parser.add_argument("--precision", choices=("bf16", "fp32"))
    args = vars(parser.parse_args())
    config = yaml.safe_load(project_path(args.pop("config")).read_text())
    if (args["pipeline"] or config.get("pipeline")) == "hierarchical":
        for key in ("denoising_steps", "insertion_interval"):
            if args[key] is not None:
                config["hierarchical"][key] = args.pop(key)
    elif args["insertion_interval"] is not None or args["waiting_override"] is not None:
        parser.error("Insertion and waiting require hierarchical inference")
    config.update({key: value for key, value in args.items() if value is not None})
    if not config.get("input"):
        parser.error("Set input in the config or pass --input with a project-relative video path")
    input_path = project_path(config["input"])
    checkpoint_value = config.get("checkpoint")
    checkpoint = None if checkpoint_value is None else project_path(checkpoint_value)
    output_path = project_path(config["output"])
    if output_path.suffix.lower() != ".mp4" or output_path == input_path:
        raise ValueError("Choose an MP4 output path distinct from the input")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    settings = run(config, input_path=input_path, checkpoint=checkpoint, output_path=output_path)
    print(yaml.safe_dump(settings, sort_keys=False), end="")


if __name__ == "__main__":
    main()
