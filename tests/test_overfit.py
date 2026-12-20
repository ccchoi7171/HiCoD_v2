"""Isolated 100-original training and memorization metrics."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import yaml

from models import ltx
from training import overfit
from training.stage1 import index


def _sample(subset: str, number: int, split: str = "train"):
    path = Path(".")
    return index.Sample(subset, str(number), subset, f"group{number}", split, path, path, path, path, 121)


class OverfitTest(unittest.TestCase):
    def test_train_only_deterministic_and_unique_across_subsets(self):
        pool = [_sample("121f", i) for i in range(100)] + [_sample("longvideos", i) for i in range(60, 140)]
        pool.extend((_sample("121f", 501, "validation"), _sample("longvideos", 502, "test")))
        selected = overfit.select_originals(pool, 1729)
        self.assertEqual(selected, overfit.select_originals(pool[::-1], 1729))
        self.assertEqual(sum(s.subset == "121f" for s in selected), 80)
        self.assertEqual(sum(s.subset == "longvideos" for s in selected), 20)
        self.assertEqual({s.split for s in selected}, {"train"})
        self.assertEqual(len({s.group for s in selected}), 100)
        with self.assertRaisesRegex(ValueError, "distinct train groups"):
            overfit.select_originals([replace(s, group="parent") for s in pool], 1729)

    def test_production_directories_are_rejected(self):
        for unsafe in (".", "dataset", "outputs", "outputs/stage1", "outputs/stage2", "outputs/checkpoints"):
            with self.assertRaises(ValueError):
                overfit._experiment(unsafe)

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        (self.root / "configs").mkdir()
        (self.root / "outputs").mkdir()
        for name in ("stage1", "stage2"):
            shutil.copy(ltx.ROOT / f"configs/{name}.yaml", self.root / "configs")
        self.enterContext(patch.object(ltx, "ROOT", self.root))
        self.enterContext(patch.object(index, "_ROOT", self.root))

    def prepare_fixture(self):
        self.enterContext(patch.object(overfit, "COUNTS", {"121f": 2, "longvideos": 1}))
        for role, folder in overfit.PATHS.items():
            for subset, count in overfit.COUNTS.items():
                directory = self.root / folder / subset
                directory.mkdir(parents=True)
                for i in range(count):
                    ext = {"videos": "mp4", "captions": "json"}.get(role, "pt")
                    (directory / f"x{i}.{ext}").write_bytes(b"test")
        cfg = overfit._config("stage1", overfit.DEFAULT)
        cfg["data"].update(overfit.PATHS)
        samples, report = index.build_index(cfg)
        return overfit._prepare(overfit._experiment(overfit.DEFAULT), samples, report["fingerprint"])

    def test_separate_physical_copies_and_balanced_coverage(self):
        result = self.prepare_fixture()
        self.assertEqual(result["stage1_samples_per_epoch"], 5)
        self.assertEqual(result["stage2_samples_per_epoch"], 3)
        root = self.root / overfit.DEFAULT
        for original in (self.root / "dataset/videos/121f").glob("*.mp4"):
            copied = root / original.relative_to(self.root)
            self.assertFalse(copied.is_symlink() or copied.samefile(original))
            self.assertEqual(copied.read_bytes(), original.read_bytes())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            overfit.prepare()

    def test_validation_duplicates_only_train_originals_in_the_explicit_experiment(self):
        self.prepare_fixture()
        cfg, (samples, report) = overfit._load(overfit.DEFAULT, "stage2")
        self.assertEqual(len(samples), 6)
        self.assertEqual([x.id for x in samples[:3]], [x.id for x in samples[3:]])
        self.assertTrue(all(x.split == "validation" for x in samples[3:]))
        self.assertEqual(len(report["members"]), 3)
        self.assertTrue(report["overfit_validation_reuses_train"])
        self.assertEqual(cfg["stage1_adapter"], "outputs/overfit100/stage1/best.safetensors")
        self.assertEqual(cfg["output_dir"], "outputs/overfit100/stage2")
        self.assertEqual(cfg["sampling"]["short_per_long"], 2)
        self.assertEqual(
            yaml.safe_load((self.root / "configs/stage2.yaml").read_text())["sampling"]["short_per_long"], 0.25
        )

    def test_refuses_modified_quartet_and_foreign_resume(self):
        self.prepare_fixture()
        with self.assertRaisesRegex(ValueError, "Resume"):
            overfit.run_stage(
                overfit.DEFAULT,
                "stage2",
                dry_run=True,
                validate=False,
                epochs=None,
                resume="outputs/stage2/last.safetensors",
            )
        (self.root / overfit.DEFAULT / "cache/videos/121f/x0.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed after preparation"):
            overfit.check()

    def test_stage_dispatch_accepts_only_isolated_paths(self):
        self.prepare_fixture()
        for stage in ("stage1", "stage2"):
            with patch(f"training.{stage}.runner.run") as run:
                overfit.run_stage(overfit.DEFAULT, stage, dry_run=True, validate=False, epochs=1, resume=None)
            self.assertEqual(run.call_args.args[0]["output_dir"], overfit.DEFAULT + "/" + stage)
            self.assertTrue(run.call_args.kwargs["dry_run"])
            self.assertEqual(len(run.call_args.kwargs["_overfit_index"][0]), 6)
        cfgpath = self.root / overfit.DEFAULT / "configs/stage1.yaml"
        cfg = yaml.safe_load(cfgpath.read_text())
        cfg["output_dir"] = "outputs/stage1"
        cfgpath.write_text(yaml.safe_dump(cfg))
        with self.assertRaisesRegex(ValueError, "output_dir"):
            overfit.check()


if __name__ == "__main__":
    unittest.main()
