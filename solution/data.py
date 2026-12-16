"""Read the three original files without normalizing prices or IDs."""

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")

SEED = 42

SIZES = {"train": 19876, "val": 3621, "test": 3349}


@dataclass(frozen=True, slots=True, repr=False)
class Chat:
    ident: str
    vertical: str
    messages: tuple[tuple[bool, str], ...]  # True means seller
    target: str | None = None

    @property
    def group(self):
        # Same key as in EDA. Preserve roles, order and all digits.
        norm = "\n".join(
            ("S " if side else "B ") + " ".join(text.casefold().split())
            for side, text in self.messages
        )
        return hashlib.sha256(norm.encode()).hexdigest()


def read_split(name, folder=Path("data")):
    path = folder / (name + ".csv")
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["chat_id", "vertical", "payload"] + (
            [] if name == "test" else ["target"]
        ):
            raise ValueError("Invalid input header")
        for r in reader:
            if (
                None in r
                or not all(v and v.strip() for v in r.values())
                or r["vertical"] not in VERTICALS
            ):
                raise ValueError("Invalid input record")
            messages = json.loads(r["payload"])
            if not messages or not all(
                type(m["side"]) is bool
                and isinstance(m["text"], str)
                and m["text"].strip()
                for m in messages
            ):
                raise ValueError("Invalid messages")
            rows.append(
                Chat(
                    r["chat_id"],
                    r["vertical"],
                    tuple((m["side"], m["text"]) for m in messages),
                    r.get("target"),
                )
            )
    if len(rows) != SIZES[name] or (
        name != "train" and len({c.ident for c in rows}) != len(rows)
    ):
        raise ValueError(f"Unexpected size or duplicate ID in {name}")
    return rows


def deduplicate(rows):
    by_id = defaultdict(list)
    for chat in rows:
        by_id[chat.ident].append(chat)
    clean, removed, conflicts = [], 0, 0
    for group in by_id.values():
        if len({(c.vertical, c.messages) for c in group}) != 1:
            raise ValueError("ID reused across different dialogs")
        if len({c.target for c in group}) > 1:
            conflicts += len(group)
        else:
            clean.append(group[0])
            removed += len(group) - 1
    return clean, removed, conflicts


def folds(folder):
    clean, removed, conflicts = deduplicate(read_split("train", folder))
    if (len(clean), removed, conflicts) != (19863, 7, 6):
        raise ValueError("Unexpected deduplication result")
    strata = [c.vertical + str(c.target != NONE) for c in clean]
    groups = [c.group for c in clean]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    parts = [[clean[i] for i in idx] for _, idx in cv.split(clean, strata, groups)]
    if sum(len({c.group for c in part}) for part in parts) != len(set(groups)) or len(
        {c.ident for part in parts for c in part}
    ) != len(clean):
        raise ValueError("Group leakage or missing rows")
    return parts


import re
from typing import NamedTuple

SPECIAL = re.compile(r"<[A-Z_]+(?:-#\d+)?>")


class Span(NamedTuple):
    message: int
    start: int
    end: int

    def text(self, chat):
        return chat.messages[self.message][1][self.start : self.end]

    def validate(self, chat):
        if not 0 <= self.message < len(chat.messages):
            raise ValueError("Invalid message index")
        seller, text = chat.messages[self.message]
        if (
            seller
            or not 0 <= self.start < self.end <= len(text)
            or any(
                m.start() < self.end and m.end() > self.start
                for m in SPECIAL.finditer(text)
            )
        ):
            raise ValueError("Invalid answer span")
        return self.text(chat)


@dataclass(frozen=True, slots=True)
class Ranking:
    span: Span | None
    confidence: float | None
    gold_rank: int | None
    count: int

    def price(self, chat):
        return self.span.validate(chat) if self.span else NONE


def occurrences(text, target):
    """Все буквальные совпадения, включая перекрывающиеся. Внутри одной реплики."""
    start = text.find(target)
    while start >= 0:
        yield start, start + len(target)
        start = text.find(target, start + 1)
