import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from solution.data import NONE, VERTICALS, Chat, Ranking, Span
from solution.ensemble import ensemble
from solution.metrics import score
from solution.output import read_prices, write_answer


def sample(i):
    return Chat(
        f"{i:03d}",
        VERTICALS[i % 4],
        ((True, "Могу за 500"), (False, f"За 12,5к заберу, заказ {i}")),
        "12,5к" if i % 2 else NONE,
    )


class TestSolution(unittest.TestCase):
    def test_exact(self):
        rows = [replace(sample(i), target="12,5к") for i in range(4)]
        self.assertEqual(score(rows, ["12,5к"] * 3 + ["12500"])["macro"], 0.75)
        self.assertEqual(score(rows, [NONE] * 4)["macro"], 0)

    def test_spans(self):
        row = sample(1)
        self.assertEqual(Span(1, 3, 8).validate(row), "12,5к")
        for s in [Span(0, 0, 1), Span(1, 2, 2), Span(1, 0, 100)]:
            with self.assertRaises(ValueError):
                s.validate(row)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "answer.csv"
            write_answer(
                p, [sample(7)], ["12,5к"], [Ranking(Span(1, 3, 8), 1, None, 1)]
            )
            self.assertEqual(read_prices(p), {"007": "12,5к"})
            with self.assertRaises(ValueError):
                write_answer(
                    p, [sample(7)], ["12"], [Ranking(Span(1, 3, 8), 1, None, 1)]
                )

    def test_calibration(self):
        cal = [sample(i) for i in range(50)]
        test = [replace(sample(i), target=None) for i in range(50, 54)]
        model = [[(5 if i % 2 else -5, Span(1, 3, 8))] for i in range(54)]
        prices, _, _ = ensemble(cal, test, {"a": model, "b": model})
        self.assertEqual(prices, [NONE, "12,5к", NONE, "12,5к"])
