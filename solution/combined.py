"""Combine train and validation only after model selection. No test access."""

from collections import defaultdict, Counter


def combine(parts, val):
    by_group = defaultdict(list)
    for r in sum(parts, []):
        by_group[r.group].append(r)
    if {r.ident for r in val} & {r.ident for r in sum(parts, [])}:
        raise ValueError("ID overlap")
    excluded = set()
    extra = []
    counts = Counter()
    for r in val:
        matches = by_group.get(r.group, [])
        if not matches:
            extra.append(r)
        elif all((m.vertical, m.target) == (r.vertical, r.target) for m in matches):
            counts["duplicates"] += 1
        else:
            excluded.add(r.group)
            counts["vertical_conflicts"] += any(
                m.vertical != r.vertical for m in matches
            )
            counts["label_conflicts"] += any(m.target != r.target for m in matches)
    result = [[r for r in part if r.group not in excluded] for part in parts]
    result[-1].extend(extra)
    counts["added"] = len(extra)
    counts["size"] = sum(map(len, result))
    counts["excluded_groups"] = len(excluded)
    return result, dict(counts)
