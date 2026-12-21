"""CPU tests for LoRA and Stage 2 optimizer-update telemetry."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from training.metrics import _probe_group, _probes, update_metrics


class _Leaf(nn.Module):
    def __init__(self, name: str) -> None:
        super().__init__()
        if name == "raw":
            self.raw = nn.Parameter(torch.ones(()))
        else:
            setattr(self, name, nn.Linear(2, 2, bias=False))


class _Model(nn.Module):
    device = torch.device("cpu")

    def __init__(self) -> None:
        super().__init__()
        block = nn.Module()
        block.key = _Leaf("up")
        block.value = _Leaf("up")
        block.gate = _Leaf("raw")
        self.hicod_fusion = nn.ModuleDict({"0": block})


class MetricsTest(unittest.TestCase):
    def test_probe_group_keeps_v1_utility_and_v2_fusion_distinct(self) -> None:
        self.assertEqual(_probe_group("base.hicod_utilities.0.output.weight"), "utility")
        self.assertEqual(_probe_group("base.hicod_fusion.0.key.up.weight"), "fusion")
        self.assertEqual(_probe_group("base.attn1.to_q.lora_B.default.weight"), "lora")

    def test_fusion_optimizer_update_is_measured_by_group(self) -> None:
        model = _Model()
        probes = _probes(model)
        self.assertEqual(len(probes), 3)
        optimizer = torch.optim.SGD([{"name": "fusion", "params": list(model.parameters()), "lr": 0.1}])
        with update_metrics(optimizer, model, True) as result:
            sum(parameter.sum() for parameter in model.parameters()).backward()
            optimizer.step()
        self.assertEqual(result["parameter_delta_groups"]["fusion"]["probes"], 3)
        self.assertEqual(result["parameter_delta_groups"]["fusion"]["changed"], 3)
        self.assertGreater(result["parameter_delta_groups"]["fusion"]["norm"], 0)


if __name__ == "__main__":
    unittest.main()
