"""Offline voting on synthetic spans, without checkpoint downloads."""
import unittest

from solution.data import Chat, Span, VERTICALS
from solution.inference import combine


class InferenceTest(unittest.TestCase):
    def test_vote(self):
        rows = [Chat(str(i), v, ((False, "Дам 2000, если сегодня"),))
                for i, v in enumerate(VERTICALS)]
        cal = dict(keys=["a", "b"], settings=dict.fromkeys(["a", "b"], [0, 1, 1, 0]),
                   threshold=dict.fromkeys(VERTICALS, 0.6))
        vote = [(3.0, Span(0, 4, 8))]
        prices, _ = combine(rows, {"a": [vote, vote, [], []], "b": [vote, [], vote, []]}, cal)
        self.assertEqual(prices, ["2000", "NONE", "NONE", "NONE"])
