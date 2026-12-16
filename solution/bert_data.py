"""Role-aware BERT input with original character offsets. No numeric candidate list."""

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from .data import NONE, SPECIAL, VERTICALS, Span, occurrences
from .weights import BASE_FOLDER

WIDTH = 16
TOPICS = dict(zip(VERTICALS, ["Товары", "Транспорт", "Недвижимость", "Услуги"]))


@dataclass(slots=True)
class Window:
    row: int
    first: bool
    ids: list[int]
    types: list[int]
    offsets: list[Span | None]
    widths: list[int]
    gold: list[int]  # flattened (start, width-1), CLS=0
    weight: float = 1.0

    def extract(self, index):
        start, extra = divmod(index, WIDTH)
        if not start or extra >= self.widths[start]:
            raise ValueError("Invalid span")
        a, b = self.offsets[start], self.offsets[start + extra]
        return Span(a.message, a.start, b.end)


def slices(length, breaks, capacity):
    """Prefer whole messages. Keep at least WIDTH-1 tokens of overlap on long turns."""
    start = 0
    while start < length:
        stop = min(start + capacity, length)
        if stop < length:
            boundary = breaks[bisect_right(breaks, stop) - 1]
            if boundary >= start + capacity * 3 // 4:
                stop = boundary
        yield start, stop
        if stop == length:
            return
        ideal = stop - capacity // 4
        boundary = breaks[bisect_left(breaks, ideal)]
        if boundary > stop - WIDTH + 1:
            boundary = breaks[bisect_right(breaks, ideal) - 1]
        start = boundary if boundary >= start + capacity // 3 else ideal


class Reader:
    def __init__(self, budget=256, split_digits=True):
        self.budget = budget
        t = Tokenizer(
            models.WordPiece.from_file(
                str(BASE_FOLDER / "vocab.txt"), unk_token="[UNK]"
            )
        )
        t.normalizer = normalizers.BertNormalizer(lowercase=False, strip_accents=False)
        t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        self.tokenizer = t
        t.no_padding()
        t.no_truncation()
        if split_digits:
            t.pre_tokenizer = pre_tokenizers.Sequence(
                [t.pre_tokenizer, pre_tokenizers.Digits(individual_digits=False)]
            )
        self.cls = t.token_to_id("[CLS]")
        self.sep = t.token_to_id("[SEP]")
        self.placeholder = t.token_to_id("[MASK]")
        self.roles = [self.encode(name).ids for name in ("Покупатель:", "Продавец:")]
        self.prefix = {
            v: [self.cls] + self.encode(topic + ". Цена покупателя?").ids + [self.sep]
            for v, topic in TOPICS.items()
        }

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def dialog(self, chat, row=0):
        ids, types, refs, breaks, gold = [], [], [], [0], []
        labeled = chat.target not in (None, NONE)
        raw_hit = False
        for i, (seller, text) in enumerate(chat.messages):
            role = self.roles[seller]
            ids.extend(role)
            refs.extend([None] * len(role))
            last = 0
            # A placeholder is context, never a valid endpoint or interior token.
            for tag in [*SPECIAL.finditer(text), None]:
                end = tag.start() if tag else len(text)
                chunk = text[last:end]
                enc = self.encode(chunk)
                if labeled and not seller and chat.target in chunk:
                    raw_hit = True
                    starts = {a: k for k, (a, _) in enumerate(enc.offsets)}
                    ends = {b: k for k, (_, b) in enumerate(enc.offsets)}
                    for a, b in occurrences(chunk, chat.target):
                        if a in starts and b in ends:
                            gold.append((len(ids) + starts[a], len(ids) + ends[b]))
                ids.extend(enc.ids)
                refs.extend(
                    [None] * len(enc.ids)
                    if seller
                    else [Span(i, last + a, last + b) for a, b in enc.offsets]
                )
                if tag:
                    last = tag.end()
                    ids.append(self.placeholder)
                    refs.append(None)
            ids.append(self.sep)
            refs.append(None)
            types.extend([int(seller)] * (len(ids) - len(types)))
            breaks.append(len(ids))

        prefix = self.prefix[chat.vertical]
        p = len(prefix)
        capacity = self.budget - p - 1
        if capacity < WIDTH * 4:
            raise ValueError("Insufficient window overlap")
        windows = []
        for lo, hi in slices(len(ids), breaks, capacity):
            offsets = [None] * p + refs[lo:hi] + [None]
            widths = [0] * len(offsets)
            widths[0] = 1
            for j in range(len(offsets) - 2, p - 1, -1):
                if offsets[j] is not None:
                    widths[j] = min(WIDTH, 1 + widths[j + 1])
            hits = [
                (a - lo + p) * WIDTH + b - a
                for a, b in gold
                if lo <= a <= b < hi and b - a < WIDTH
            ]
            window = Window(
                row,
                lo == 0,
                prefix + ids[lo:hi] + [self.sep],
                [0] * p + types[lo:hi] + [0],
                offsets,
                widths,
                hits or [0],
            )
            for hit in hits:
                if window.extract(hit).validate(chat) != chat.target:
                    raise ValueError("Token alignment error")
            windows.append(window)
        for w in windows:
            w.weight = 1 / len(windows)
        stats = dict(
            rows=1,
            windows=len(windows),
            multi=int(len(windows) > 1),
            tokens=sum(len(w.ids) for w in windows),
            T=int(labeled),
            raw=int(raw_hit),
            aligned=int(bool(gold)),
            width=int(any(b - a < WIDTH for a, b in gold)),
            first=int(windows[0].gold != [0]),
            reachable=int(any(w.gold != [0] for w in windows)),
        )
        return windows, stats

    def dataset(self, rows, train=False, collect=True):
        windows = []
        stats = {v: Counter() for v in (*VERTICALS, "all")}
        for i, chat in enumerate(rows):
            batch, counts = self.dialog(chat, i)
            counts["excluded"] = int(train and counts["T"] and not counts["reachable"])
            if collect and not counts["excluded"]:
                windows.extend(batch)
            for key in (chat.vertical, "all"):
                stats[key].update(counts)
        return windows, stats
