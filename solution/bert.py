"""Extract any short buyer span or CLS. All legal spans compete in one softmax."""

import math
import random
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel

from .bert_data import WIDTH
from .data import NONE, Ranking
from .weights import BASE_FILES, BASE_FOLDER, verify


class Extractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        folder = BASE_FOLDER
        config = BertConfig.from_json_file(str(folder / "config.json"))
        self.bert = BertModel(config, add_pooling_layer=False)
        if pretrained:
            weights = folder / "pytorch_model.bin"
            verify(weights, BASE_FILES[weights.name])
            tensors = torch.load(weights, map_location="cpu", weights_only=True)
            state = {
                k.removeprefix("bert."): v
                for k, v in tensors.items()
                if k.startswith(("bert.embeddings.", "bert.encoder."))
                and not k.endswith("position_ids")
            }
            self.bert.load_state_dict(state, strict=True)
        self.bert.embeddings.word_embeddings.requires_grad_(False)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(config.hidden_size, 2)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("steps", torch.arange(WIDTH), persistent=False)

    def forward(self, ids, types, widths):
        hidden = self.bert(
            input_ids=ids, attention_mask=ids.ne(0), token_type_ids=types
        ).last_hidden_state
        hidden = self.dropout(hidden)
        start, end = self.head(hidden).float().unbind(-1)
        pairs = start.unsqueeze(-1) + F.pad(end, (0, WIDTH - 1)).unfold(1, WIDTH, 1)
        # Only CLS,CLS is legal for null. No cross-role or cross-message endpoints.
        return pairs.masked_fill(
            self.steps >= widths.unsqueeze(-1), -torch.inf
        ).flatten(1)


def marginal_loss(scores, gold, weights):
    correct = scores.gather(1, gold.clamp_min(0)).masked_fill(gold < 0, -torch.inf)
    loss = scores.logsumexp(dim=1) - correct.logsumexp(dim=1)
    return (loss * weights).mean()


def batches(windows, batch_size, seed=None):
    rng = random.Random(seed)
    order = list(windows)
    if seed is not None:
        rng.shuffle(order)
    # Bucket nearby lengths for dynamic padding. Shuffle batches each epoch.
    order.sort(key=lambda w: len(w.ids) // 16)
    groups = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if seed is not None:
        rng.shuffle(groups)
    return groups


def inputs(batch, device):
    length = max(len(w.ids) for w in batch)
    array = np.zeros((3, len(batch), (length + 7) // 8 * 8), dtype=np.int64)
    for i, w in enumerate(batch):
        array[:, i, : len(w.ids)] = (w.ids, w.types, w.widths)
    return torch.from_numpy(array).to(device, non_blocking=True)


def labels(batch, device):
    indices = np.full((len(batch), max(len(w.gold) for w in batch)), -1, dtype=np.int64)
    for i, w in enumerate(batch):
        indices[i, : len(w.gold)] = w.gold
    return (
        torch.from_numpy(indices).to(device, non_blocking=True),
        torch.tensor([w.weight for w in batch], device=device),
    )


def timersync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


def train(
    model,
    windows,
    device,
    epochs=3,
    lr=2e-5,
    batch_size=16,
    seed=42,
    head_mult=1,
    loss_fn=marginal_loss,
):
    steps = math.ceil(len(windows) / batch_size) * epochs
    warm = max(1, int(steps * 0.1))
    optimizer = torch.optim.AdamW(
        [
            {"params": model.bert.parameters(), "lr": lr},
            {
                "params": [
                    v for k, v in model.named_parameters() if not k.startswith("bert.")
                ],
                "lr": lr * head_mult,
            },
        ],
        weight_decay=0.01,
        fused=device == "cuda",
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / warm, (steps - step) / max(1, steps - warm)),
    )
    model.train()
    history = []
    for epoch in range(epochs):
        start = timersync(device)
        total = torch.zeros((), device=device)
        groups = batches(windows, batch_size, seed + epoch)

        for i, group in enumerate(groups):
            x = inputs(group, device)
            gold, weights = labels(group, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                scores = model(*x)
            loss = loss_fn(scores, gold, weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(group)
        stats = dict(
            epoch=epoch + 1,
            seconds=timersync(device) - start,
            loss=total.item() / len(windows),
        )
        if not math.isfinite(stats["loss"]):
            raise ValueError("Non-finite training loss")
        history.append(stats)
        print(stats, flush=True)
    optimizer.zero_grad(set_to_none=True)
    return history


def merge(row, outputs, top3=None):
    # Max over duplicate positions/windows and equal strings. Label only used for diagnostics.
    best = {}
    for w, margins in outputs:
        for i in np.flatnonzero(np.isfinite(margins[1:])) + 1:
            pos = w.extract(int(i))
            key = pos.text(row)
            value = (float(margins[i]), pos)
            if key not in best or value > best[key]:
                best[key] = value
    if top3 is not None:
        top3.append(sorted(best.values(), reverse=True)[:3])
    if not best:
        return Ranking(None, None, None, 0)
    top = max(best.values())
    rank = None
    if row.target not in (NONE, None) and row.target in best:
        rank = 1 + sum(value > best[row.target] for value in best.values())
    return Ranking(top[1], float(expit(top[0])), rank, len(best))


@torch.inference_mode()
def infer(model, windows, rows, device, first=False, batch_size=32, *, top3=None):
    model.eval()
    outputs = [[] for _ in rows]
    for group in batches(windows, batch_size):
        x = inputs(group, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(*x)
        margins = (logits - logits[:, :1]).cpu().numpy()
        for w, values in zip(group, margins):
            outputs[w.row].append((w, values))
    result = [merge(c, logits, top3) for c, logits in zip(rows, outputs, strict=True)]
    if first:
        head = [
            r
            if len(all_windows) == 1
            else merge(c, [x for x in all_windows if x[0].first])
            for c, all_windows, r in zip(rows, outputs, result)
        ]
        return result, head
    return result
