import unittest
from dataclasses import replace

from solution.combined import combine
from solution.data import Chat, VERTICALS


class TestCombined(unittest.TestCase):
    def test_duplicates_and_conflicts(self):
        a, b, c = [
            Chat(str(i), VERTICALS[0], ((False, f"Дам {i}"),), str(i))
            for i in range(3)
        ]
        parts = [[a], [b]]
        val = [replace(a, ident="3"), replace(b, ident="4", vertical=VERTICALS[1]), c]
        result, audit = combine(parts, val)
        self.assertEqual(result, [[a], [c]])
        self.assertEqual(parts, [[a], [b]])
        self.assertEqual(audit["duplicates"], 1)
        self.assertEqual(audit["vertical_conflicts"], 1)
        self.assertEqual(audit["excluded_groups"], 1)
        self.assertEqual(audit["size"], 2)
        with self.assertRaises(ValueError):
            combine(parts, [a])
