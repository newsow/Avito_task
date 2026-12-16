"""Reproduce the punctuation error from the README using a synthetic offer."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from solution import weights
from solution.data import Chat

CACHE = Path(os.environ.get("MODEL_CACHE", "work/models"))
TOKENIZER = CACHE / weights.XLM_REVISION / "tokenizer.json"


class TokenizationTest(unittest.TestCase):
    @unittest.skipUnless(TOKENIZER.is_file(), "Run after downloading the XLM-R tokenizer")
    def test_price_before_comma(self):
        from tokenizers import Tokenizer
        from solution import roberta

        text = "Дам 2000, если сегодня"
        row = Chat("synthetic", "Goods", ((False, text),), "2000")
        original = Tokenizer.from_file(str(TOKENIZER))
        with patch.object(weights, "CACHE", CACHE):
            roberta.configure(xlm=True)
            with patch.object(roberta, "tokenizer", original):
                _, refs, _ = roberta.tokenize_dialog(row)
                self.assertEqual(roberta.gold_spans(row, refs), (True, []))
            _, refs, _ = roberta.tokenize_dialog(row)
            found, spans = roberta.gold_spans(row, refs)
            self.assertTrue(found)
            self.assertEqual(len(spans), 1)
            start, end = spans[0]
            self.assertEqual(text[refs[start][1] : refs[end][2]], row.target)
