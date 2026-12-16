"""One abstention decision per dialog. Thresholds are fitted on held-out data."""

from itertools import groupby

from .data import NONE, VERTICALS
from .metrics import score


def optimum(rows, rankings, verticals):
    totals = {
        v: sum(c.vertical == v and c.target != NONE for c in rows) for v in verticals
    }
    ordered = sorted(
        (
            (r.confidence, c.vertical, int(r.gold_rank == 1))
            for c, r in zip(rows, rankings, strict=True)
            if c.vertical in totals and r.span is not None
        ),
        reverse=True,
    )
    if not sum(totals.values()) or not ordered or ordered[0][0] == ordered[-1][0]:
        return None
    predicted, exact = dict.fromkeys(verticals, 0), dict.fromkeys(verticals, 0)
    # A finite interval wins ties, then its width and finally its stricter midpoint.
    best = (0.0, -1.0, 1.0)
    threshold = "none"
    for value, tied in groupby(ordered, key=lambda x: x[0]):
        for _, v, hit in tied:
            predicted[v] += 1
            exact[v] += hit
        objective = sum(
            2 * exact[v] / max(1, totals[v] + predicted[v]) for v in verticals
        )
        n = sum(predicted.values())
        if n == len(ordered):
            point, key = "all", (objective, -1.0, 0.0)
        else:
            low = ordered[n][0]
            point = (low + value) / 2
            if point <= low:  # consecutive representable floats
                point = value
            key = (objective, value - low, point)
        if key > best:
            best, threshold = key, point
    return threshold


def numeric(t):
    return {"none": 1.0, "all": 0.0}.get(t, t)


def thresholds(rows, rankings):
    common = optimum(rows, rankings, VERTICALS)
    if common is None:
        common = 0.5
    independent, halfway = {}, {}
    for v in VERTICALS:
        t = optimum(rows, rankings, [v])
        independent[v] = common if t is None else t
        halfway[v] = (
            common if independent[v] == common else (numeric(common) + numeric(t)) / 2
        )
    return {"T0": dict.fromkeys(VERTICALS, common), "T1": halfway, "T2": independent}


def decisions(rows, rankings, limits):
    prices = []
    for c, r in zip(rows, rankings, strict=True):
        t = limits[c.vertical]
        accept = r.span is not None and (
            t == "all" or (t != "none" and r.confidence >= t)
        )
        prices.append(r.price(c) if accept else NONE)
    return prices


def assess(rows, rankings, prices):
    metrics = score(rows, prices)
    for v, m in [*metrics["verticals"].items(), ("all", metrics["pooled"])]:
        relevant = [
            r.gold_rank
            for c, r in zip(rows, rankings)
            if c.target != NONE and (v == "all" or v == c.vertical)
        ]
        k = sum(x is not None for x in relevant)
        first = relevant.count(1)
        m.update(
            K=k,
            unavailable=m["T"] - k,
            top1=first,
            top3=sum(x is not None and x <= 3 for x in relevant),
            lost_threshold=first - m["C"],
        )
    return metrics
