"""Exact Match Macro-F1 and disjoint error counts."""

from .data import NONE, VERTICALS


def index(pairs):
    result = {}
    for key, value in pairs:
        if (
            not all(isinstance(s, str) and s.strip() for s in (key, value))
            or key in result
        ):
            raise ValueError("Empty value, non-string or duplicate chat_id")
        result[key] = value
    return result


def breakdown(rows, pred):
    p = sum(pred[c.ident] != NONE for c in rows)
    t = sum(c.target != NONE for c in rows)
    correct = sum(pred[c.ident] == c.target != NONE for c in rows)
    fp = sum(c.target == NONE and pred[c.ident] != NONE for c in rows)
    missed = sum(c.target != NONE and pred[c.ident] == NONE for c in rows)
    wrong = t - missed - correct
    assert p == correct + fp + wrong
    return dict(
        n=len(rows),
        P=p,
        T=t,
        C=correct,
        false_price=fp,
        missed=missed,
        wrong_price=wrong,
        none_rate=1 - p / len(rows),
        precision=correct / p if p else 0.0,
        recall=correct / t if t else 0.0,
        f1=2 * correct / (p + t) if p + t else 0.0,
        accuracy=1 - (fp + missed + wrong) / len(rows),
    )


def evaluate(rows, predictions):
    """Predictions are (chat_id, target_price) pairs in arbitrary order."""
    gold = index((c.ident, c.target) for c in rows)
    pred = index(predictions)
    if gold.keys() != pred.keys() or {c.vertical for c in rows} != set(VERTICALS):
        raise ValueError("Mismatched IDs or incorrect verticals")
    stats = {
        v: breakdown([c for c in rows if c.vertical == v], pred) for v in VERTICALS
    }
    return dict(
        macro=sum(s["f1"] for s in stats.values()) / 4,
        verticals=stats,
        pooled=breakdown(rows, pred),
    )


def score(rows, prices):
    return evaluate(rows, zip((c.ident for c in rows), prices, strict=True))
