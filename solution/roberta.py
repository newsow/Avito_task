import json
import os
import re
import time
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
)
from tokenizers import Tokenizer, models, pre_tokenizers

SEED, WIDTH = 42, 16
NONE = "NONE"
TOPICS = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}


@dataclass
class Dialog:
    vertical: str
    messages: tuple
    target: str | None


from . import weights as sources
from transformers import XLMRobertaConfig, XLMRobertaModel


def configure(xlm):
    global MODEL, tokenizer, PAD, BOS, EOS, MASK, PREFIX, XLM
    XLM = xlm
    if xlm:
        MODEL = sources.CACHE / sources.XLM_REVISION
        from tokenizers import Regex

        tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                tokenizer.pre_tokenizer,
                pre_tokenizers.Split(Regex("▁?[0-9]+"), behavior="isolated"),
            ]
        )
        PAD, BOS, EOS, MASK = [
            tokenizer.token_to_id(k) for k in ("<pad>", "<s>", "</s>", "<mask>")
        ]
        assert (PAD, BOS, EOS, MASK) == (1, 0, 2, 250001)
    else:
        MODEL = sources.ROBERTA_FOLDER
        vocab = json.loads((MODEL / "vocab.json").read_text(encoding="utf-8"))
        PAD, BOS, EOS, MASK = (vocab[k] for k in ("<pad>", "<s>", "</s>", "<mask>"))
        assert (PAD, BOS, EOS, MASK) == (0, 1, 2, 4)
        tokenizer = Tokenizer(
            models.BPE.from_file(str(MODEL / "vocab.json"), str(MODEL / "merges.txt"))
        )
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    PREFIX = {
        v: [BOS] + encode(topic + ". Цена покупателя?").ids + [EOS]
        for v, topic in TOPICS.items()
    }


SPECIAL = re.compile(r"<[A-Z_]+(?:-#\d+)?>")


def encode(text):
    return tokenizer.encode(text, add_special_tokens=False)


def boundaries(text, offsets, message, shift):
    for j, (a, b) in enumerate(offsets):
        first = j == 0 or offsets[j - 1][1] <= a
        last = j + 1 == len(offsets) or b <= offsets[j + 1][0]
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        yield (
            message,
            shift + a if first and a < b else None,
            shift + b if last and a < b else None,
        )


def message_tokens(text, seller, message):
    # Отдельный токен-маска разрывает цепочку разрешённых позиций.
    ids = encode("Продавец:" if seller else "Покупатель:").ids
    refs = [None] * len(ids)
    start = 0
    for tag in [*SPECIAL.finditer(text), None]:
        chunk = text[start : tag.start() if tag else len(text)]
        enc = encode(chunk)
        ids.extend(enc.ids)
        refs.extend(
            [None] * len(enc.ids)
            if seller
            else boundaries(chunk, enc.offsets, message, start)
        )
        if tag:
            ids.append(MASK)
            refs.append(None)
            start = tag.end()
    return ids + [EOS], refs + [None]


def slices(length, breaks, capacity):
    if capacity < WIDTH * 4:
        raise ValueError("Слишком короткое окно")
    start = 0
    while start < length:
        stop = min(start + capacity, length)
        if stop < length:
            boundary = breaks[bisect_right(breaks, stop) - 1]
            if boundary >= start + capacity * 3 // 4:
                stop = boundary
        yield start, stop
        if stop == length:
            break
        ideal = stop - capacity // 4
        boundary = breaks[bisect_left(breaks, ideal)]
        if boundary > stop - WIDTH + 1:
            boundary = breaks[bisect_right(breaks, ideal) - 1]
        start = boundary if boundary >= start + capacity // 3 else ideal


@dataclass
class Window:
    row: int
    ids: list
    refs: list
    widths: list
    ends: list
    gold: list
    weight: float = 1.0

    def span(self, key):
        a, d = divmod(key, WIDTH)
        if a == 0 or d >= self.widths[a] or not self.ends[a + d]:
            raise ValueError("Недопустимый фрагмент")
        m, left, _ = self.refs[a]
        return m, left, self.refs[a + d][2]


def tokenize_dialog(row):
    ids, refs, breaks = [], [], [0]
    for m, (seller, text) in enumerate(row.messages):
        tokens, mapping = message_tokens(text, seller, m)
        ids.extend(tokens)
        refs.extend(mapping)
        breaks.append(len(ids))
    return ids, refs, breaks


def gold_spans(row, refs):
    # Разметка не влияет на формирование входа и маски.
    starts = {(r[0], r[1]): i for i, r in enumerate(refs) if r and r[1] is not None}
    ends = {(r[0], r[2]): i for i, r in enumerate(refs) if r and r[2] is not None}
    raw, aligned = False, []
    if row.target not in (NONE, None):
        for m, (seller, text) in enumerate(row.messages):
            if seller:
                continue
            left = text.find(row.target)
            while left != -1:
                right = left + len(row.target)
                if not SPECIAL.search(text[left:right]):
                    raw = True
                    a, b = starts.get((m, left)), ends.get((m, right))
                    if (
                        a is not None
                        and b is not None
                        and a <= b
                        and None not in refs[a : b + 1]
                    ):
                        aligned.append((a, b))
                left = text.find(row.target, left + 1)
    return raw, aligned


def make_windows(row, index, budget, tokenized=None):
    ids, refs, breaks = tokenized or tokenize_dialog(row)
    prefix = PREFIX[row.vertical]
    raw, aligned = gold_spans(row, refs)
    short = [(a, b) for a, b in aligned if b - a < WIDTH]
    result = []
    for lo, hi in slices(len(ids), breaks, budget - len(prefix) - 1):
        mapping = [None] * len(prefix) + refs[lo:hi] + [None]
        widths = [0] * len(mapping)
        ends = [False] * len(mapping)
        widths[0], ends[0] = 1, True
        run = 0
        for j in range(len(mapping) - 1, 0, -1):
            ref = mapping[j]
            run = run + 1 if ref else 0
            if ref:
                widths[j] = min(run, WIDTH) if ref[1] is not None else 0
                ends[j] = ref[2] is not None
        gold = [
            (len(prefix) + a - lo) * WIDTH + b - a
            for a, b in short
            if lo <= a <= b < hi
        ]
        w = Window(
            index, prefix + ids[lo:hi] + [EOS], mapping, widths, ends, gold or [0]
        )
        for key in gold:
            m, left, right = w.span(key)
            seller, text = row.messages[m]
            if (
                seller
                or text[left:right] != row.target
                or SPECIAL.search(text[left:right])
            ):
                raise ValueError("Ошибка восстановления эталона")
        result.append(w)
    for w in result:
        w.weight = 1 / len(result)
    counts = dict(
        rows=1,
        T=int(row.target not in (NONE, None)),
        raw=int(raw),
        aligned=int(bool(aligned)),
        width=int(bool(short)),
        first=int(result[0].gold != [0]),
        reachable=int(any(w.gold != [0] for w in result)),
        windows=len(result),
        multi=int(len(result) > 1),
        tokens=sum(len(w.ids) for w in result),
    )
    return result, counts


import math
import random

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import RobertaConfig, RobertaModel


class Extractor(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = (XLMRobertaConfig if XLM else RobertaConfig).from_json_file(
            str(MODEL / "config.json")
        )
        assert cfg.type_vocab_size == 1 and cfg.pad_token_id == 1
        self.backbone = (XLMRobertaModel if XLM else RobertaModel)(
            cfg, add_pooling_layer=False
        )
        self.backbone.embeddings.word_embeddings.padding_idx = PAD
        assert cfg.num_hidden_layers == TRAIN_LAYERS == 24
        self.backbone.requires_grad_(True)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(cfg.hidden_size, 2)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("delta", torch.arange(WIDTH), persistent=False)

    def forward(self, ids, mask, widths, ends):
        # Начало фразы <s> имеет ID 1, но позицию 2. Padding имеет позицию 1.
        positions = mask.long().cumsum(1) * mask + 1
        hidden = self.backbone(
            input_ids=ids, attention_mask=mask, position_ids=positions
        ).last_hidden_state
        start, end = self.head(self.dropout(hidden)).float().unbind(-1)
        right = F.pad(end, (0, WIDTH - 1)).unfold(1, WIDTH, 1)
        valid_end = F.pad(ends, (0, WIDTH - 1)).unfold(1, WIDTH, 1)
        valid = (self.delta < widths.unsqueeze(-1)) & valid_end
        logits = start.unsqueeze(-1) + right
        return logits.masked_fill(~valid, -torch.inf).flatten(1)


def prepare(rows, training=False):
    windows, stats = [], Counter()
    for i, row in enumerate(rows):
        items, counts = make_windows(row, i, BUDGET)
        stats.update(counts)
        if training and counts["T"] and not counts["reachable"]:
            stats["excluded"] += 1
            continue
        windows.extend(items)
    return windows, stats


def batch_tensors(batch):
    length = math.ceil(max(len(w.ids) for w in batch) / 8) * 8
    ids = np.full((len(batch), length), PAD, dtype=np.int64)
    widths = np.zeros_like(ids)
    mask = np.zeros(ids.shape, dtype=bool)
    ends = np.zeros_like(mask)
    for i, w in enumerate(batch):
        n = len(w.ids)
        ids[i, :n] = w.ids
        mask[i, :n] = True
        widths[i, :n] = w.widths
        ends[i, :n] = w.ends
    return tuple(torch.from_numpy(x).to(DEVICE) for x in (ids, mask, widths, ends))


def batches(windows, size, seed=None):
    order = list(windows)
    rng = random.Random(seed)
    if seed is not None:
        rng.shuffle(order)
    order.sort(key=lambda w: len(w.ids) // 16)
    groups = [order[i : i + size] for i in range(0, len(order), size)]
    if seed is not None:
        rng.shuffle(groups)
    return groups


@torch.inference_mode()
def predict(rows):
    model.eval()
    blind = [Dialog(r.vertical, r.messages, None) for r in rows]
    windows, _ = prepare(blind)
    ranks = [[] for _ in rows]
    for batch in batches(windows, MICRO):
        with torch.autocast(DEVICE, dtype=AMP, enabled=DEVICE == "cuda"):
            logits = model(*batch_tensors(batch))
        margins = (logits - logits[:, :1]).cpu().numpy()
        if np.isnan(margins).any() or np.isposinf(margins).any():
            raise ValueError("Ошибка точности расчёта при инференсе")
        for w, values in zip(batch, margins):
            row = blind[w.row]
            best = {text: (score, pos) for score, text, pos in ranks[w.row]}
            for key in np.flatnonzero(np.isfinite(values[1:])) + 1:
                pos = w.span(int(key))
                m, a, b = pos
                seller, message = row.messages[m]
                text = message[a:b]
                if seller or not text or SPECIAL.search(text):
                    raise ValueError("Недопустимый ответ")
                pair = (float(values[key]), pos)
                if text not in best or pair > best[text]:
                    best[text] = pair
            ranks[w.row] = sorted(
                ((s, text, pos) for text, (s, pos) in best.items()),
                key=lambda item: (item[0], item[2]),
                reverse=True,
            )[:5]
    return ranks


def confidence(rank):
    return (
        float(torch.sigmoid(torch.tensor(rank[0][0], dtype=torch.float64)))
        if rank
        else -1.0
    )


def load_backbone(model):
    weights = (
        load_file(MODEL / "model.safetensors")
        if XLM
        else torch.load(
            MODEL / "pytorch_model.bin", map_location="cpu", weights_only=True
        )
    )
    state = {
        k.removeprefix("roberta."): v
        for k, v in weights.items()
        if k.startswith("roberta.")
        and not k.startswith("roberta.pooler.")
        and not k.endswith("position_ids")
    }
    model.backbone.load_state_dict(state, strict=True)


def loss_sum(logits, batch):
    gold = np.full((len(batch), max(len(w.gold) for w in batch)), -1, dtype=np.int64)
    for i, w in enumerate(batch):
        gold[i, : len(w.gold)] = w.gold
    idx = torch.from_numpy(gold).to(DEVICE)
    hits = logits.gather(1, idx.clamp_min(0)).masked_fill(idx < 0, -torch.inf)
    losses = logits.logsumexp(1) - hits.logsumexp(1)
    weights = torch.tensor([w.weight for w in batch], device=DEVICE)
    return (losses * weights).sum()


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


# Дообучение
#
# Эффективный батч 16 окон. Аккумулируем градиент до полного батча и делим
# на фактическое число окон. Прогрев 10% шагов, затем линейное уменьшение LR.
# При FP16 используем масштабирование градиента и учитываем пропущенные шаги.


def train(windows):
    optim = torch.optim.AdamW(parameters, lr=LR, weight_decay=0.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP == torch.float16, init_scale=1024)
    total = math.ceil(len(windows) / BATCH) * EPOCHS
    warmup = max(1, int(total * 0.1))
    history, step = [], 0
    model.train()
    for epoch in range(len(history), EPOCHS):
        start = now()
        total_loss = torch.zeros((), device=DEVICE)
        skipped = 0
        for group in batches(windows, BATCH, SEED + epoch):
            rate = min((step + 1) / warmup, (total - step) / max(1, total - warmup))
            optim.param_groups[0]["lr"] = LR * rate
            optim.zero_grad(set_to_none=True)
            for i in range(0, len(group), MICRO):
                batch = group[i : i + MICRO]
                with torch.autocast(DEVICE, dtype=AMP):
                    logits = model(*batch_tensors(batch))
                loss = loss_sum(logits, batch)
                scaler.scale(loss / len(group)).backward()
                total_loss += loss.detach()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(parameters, 1.0)
            scale = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            skipped += int(scaler.get_scale() < scale)
            step += 1
        stats = dict(
            epoch=epoch + 1,
            seconds=now() - start,
            loss=total_loss.item() / len(windows),
            skipped_steps=skipped,
            steps=math.ceil(len(windows) / BATCH),
        )
        if not math.isfinite(stats["loss"]) or skipped == stats["steps"]:
            raise ValueError("Нет успешного обновления весов или loss не конечен")
        history.append(stats)
        print(stats, flush=True)
    optim.zero_grad(set_to_none=True)
    return history


# Запуск обучения

DEVICE = "cuda"
AMP = torch.float16
TRAIN_LAYERS = 24
EPOCHS, LR, BATCH = 3, 1e-5, 16


def initialize(seed, size, checkpoint=None):
    global BUDGET, MICRO, SEED, model, parameters
    SEED, BUDGET, MICRO = seed, size, 4 if XLM else 2048 // size
    torch.manual_seed(seed)
    with torch.device(DEVICE):
        model = Extractor()
    if checkpoint is None:
        load_backbone(model)
    else:
        model.load_state_dict(load_file(checkpoint))
    parameters = list(model.parameters())


def fit(rows, path):
    windows, stats = prepare(rows, training=True)
    print(dict(stats))
    train(windows)
    save_file(model.state_dict(), path)
