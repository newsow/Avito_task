"""Per-encoder calibration on held-out groups and exact-text voting."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibration import decisions, thresholds
from .data import NONE, Ranking


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=12.5, max_iter=500))


def ensemble(cal, rows, models):
    """models contains each member's candidates in calibration + prediction order."""
    all_rows = cal + rows
    votes = [{} for _ in all_rows]
    for key, options in models.items():
        if len(options) != len(all_rows):
            raise ValueError(f"Incomplete positions for {key}")
        examples = [
            (i, pos, margin, pos.validate(all_rows[i]))
            for i, g in enumerate(options)
            for margin, pos in g[:3]
        ]
        x = np.array([[v] for _, _, v, _ in examples])
        y = np.array(
            [text == cal[i].target for i, _, _, text in examples if i < len(cal)], int
        )
        groups = [row.group for row in cal]
        g = np.array([groups[i] for i, _, _, _ in examples if i < len(cal)])
        p = np.empty(len(examples))
        for tr, va in GroupKFold(5).split(x[: len(y)], y, g):
            p[va] = classifier().fit(x[tr], y[tr]).predict_proba(x[va])[:, 1]
        if len(y) < len(x):
            p[len(y) :] = (
                classifier().fit(x[: len(y)], y).predict_proba(x[len(y) :])[:, 1]
            )
        for (i, pos, _, text), prob in zip(examples, p, strict=True):
            prev = votes[i].get(text, (0.0, pos))
            votes[i][text] = (prev[0] + prob / len(models), pos)
    ranks = []
    for i, choices in enumerate(votes):
        if not choices:
            ranks.append(Ranking(None, None, None, 0))
            continue
        text, (value, pos) = max(choices.items(), key=lambda z: z[1][0])
        hit = i < len(cal) and cal[i].target == text != NONE
        ranks.append(Ranking(pos, float(value), 1 if hit else None, len(choices)))
    t = thresholds(cal, ranks[: len(cal)])["T0"]
    ranks = ranks[len(cal) :]
    return decisions(rows, ranks, t), ranks, t
