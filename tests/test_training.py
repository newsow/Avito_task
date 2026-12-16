"""Optional synthetic integration test on CUDA with locally available base models."""

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from solution import weights
from solution.data import VERTICALS, Chat
from solution.ensemble import ensemble
from solution.output import write_answer
from solution.run import member


@unittest.skipUnless(
    os.getenv("CHECK_TRAINING"), "Set CHECK_TRAINING=1 to test training on CUDA"
)
class TrainingTest(unittest.TestCase):
    def test_synthetic_bert(self):
        import torch

        torch.set_num_threads(2)
        weights.BASE_FOLDER = (
            Path(os.environ.get("MODEL_CACHE", "work/models")) / weights.BASE_REVISION
        )

        def row(i):
            price = str(i + 1000)
            return Chat(
                str(i),
                VERTICALS[i % 4],
                (
                    (True, "Добрый день"),
                    (
                        False,
                        f"Готов купить за {price}"
                        if i % 2
                        else f"Модель {price} года?",
                    ),
                ),
                price if i % 2 else "NONE",
            )

        rows = [row(i) for i in range(112)]
        fit, cal, blind = (
            rows[:64],
            rows[64:104],
            [replace(r, target=None) for r in rows[104:]],
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "n4.safetensors"
            groups = [[replace(r, target=None) for r in cal], blind]
            a = member("n4", 42, 256, fit, groups, path, False)
            b = member("n4", 42, 256, fit, groups, path, True)
            self.assertEqual(a, b)
            prices, ranks, _ = ensemble(cal, blind, {"n4": b})
            write_answer(Path(d) / "answer.csv", blind, prices, ranks)
