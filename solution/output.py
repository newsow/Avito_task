import csv

from .data import NONE
from .metrics import index

HEADER = ["chat_id", "target_price"]


def read_prices(path):
    with path.open(encoding="utf-8", newline="") as stream:
        r = csv.reader(stream, strict=True)
        if next(r, None) != HEADER:
            raise ValueError("Invalid prediction header")
        return index(r)


def write_answer(path, rows, prices, rankings):
    expected = index((c.ident, p) for c, p in zip(rows, prices, strict=True))
    for c, rank, price in zip(rows, rankings, prices, strict=True):
        if price != NONE and (rank.span is None or rank.span.validate(c) != price):
            raise ValueError("Prediction is not the selected buyer span")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(expected.items())
    if read_prices(path) != expected:
        raise ValueError("Prediction file differs from original answers")
