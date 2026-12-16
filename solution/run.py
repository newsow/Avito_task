"""Train members sequentially, calibrate, export a validated answer."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import argparse
import gc
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from . import weights
from .data import Span, folds, read_split
from .ensemble import ensemble
from .metrics import score
from .output import write_answer


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def roberta_predictions(model, rows):
    result = []
    for start in range(0, len(rows), 512):
        for g in model.predict(rows[start : start + 512]):
            result.append([(v, Span(*p)) for v, _, p in g])
    return result


def member(key, seed, size, train, groups, path, external):
    import torch
    from safetensors.torch import load_file, save_file

    torch.manual_seed(seed)
    ready = path.is_file()
    if external and not ready:
        raise FileNotFoundError(path)
    if key == "n4":
        from . import bert
        from .bert_data import Reader

        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("ruBERT requires CUDA with native BF16")
        torch.use_deterministic_algorithms(True)
        reader = Reader(size)
        model = bert.Extractor(pretrained=not ready)
        if ready:
            model.load_state_dict(load_file(path))
        model.cuda()
        if not ready:
            windows, _ = reader.dataset(train, train=True)
            bert.train(model, windows, "cuda", seed=seed)
            del windows
            save_file(model.state_dict(), path)
        result = []
        for rows in groups:
            windows, _ = reader.dataset(rows)
            bert.infer(model, windows, rows, "cuda", top3=result)
        torch.use_deterministic_algorithms(False)
        return result
    from . import roberta

    roberta.configure(key == "xlm")
    roberta.initialize(seed, size, path if ready else None)
    if not ready:
        roberta.fit(train, path)
    try:
        return sum([roberta_predictions(roberta, rows) for rows in groups], [])
    finally:
        del roberta.model, roberta.parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/final.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument(
        "--checkpoints",
        type=Path,
        help="Existing member weights, one <key>.safetensors file per model",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Evaluate on val instead of exporting test",
    )
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    cfg = json.loads(args.config.read_text())
    root = args.work_dir
    weights.CACHE = root / "models"
    weights.ROBERTA_FOLDER = weights.CACHE / weights.ROBERTA_REVISION
    weights.BASE_FOLDER = weights.CACHE / weights.BASE_REVISION
    parts = folds(args.data_dir)
    train = sum([parts[i] for i in cfg["fit_folds"]], [])
    cal = parts[cfg["calibration_fold"]]
    if {r.group for r in train} & {r.group for r in cal}:
        raise ValueError("Group leakage")
    split = "val" if args.validate else "test"
    targets = read_split(split, args.data_dir)
    groups = [[replace(r, target=None) for r in seq] for seq in (cal, targets)]
    members = {}
    for base in (True, False, "xlm"):
        weights.fetch(base)
    from .combined import combine

    fit_all, audit = combine(parts, read_split("val", args.data_dir))
    if audit["size"] != 23479:
        raise ValueError("Unexpected overlap between train and val")
    signature = (
        digest(args.data_dir / "val.csv")
        + digest(args.config)
        + digest(args.data_dir / "train.csv")
    )
    directory = (
        root / "checkpoints" / hashlib.sha256(signature.encode()).hexdigest()[:16]
    )
    directory.mkdir(parents=True, exist_ok=True)
    for k, (seed, size) in cfg["members"].items():
        print("Member", k, flush=True)

        def stage(name, training, batches):
            base = (args.checkpoints or directory) / name
            if not args.checkpoints:
                base.mkdir(exist_ok=True)
            path = base / (k + ".safetensors")
            manifest = path.with_suffix(".sha256")
            if (
                not args.checkpoints
                and path.exists()
                and digest(path) != manifest.read_text()
            ):
                raise ValueError(f"Corrupt checkpoint {k}")
            result = member(
                k, seed, size, training, batches, path, bool(args.checkpoints)
            )
            if not args.checkpoints:
                manifest.write_text(digest(path))
            gc.collect()
            torch.cuda.empty_cache()
            return result

        if args.validate:
            members[k] = stage("before", train, groups)
        else:
            calibration = stage("before", train, groups[:1])
            final = stage("refit", sum(fit_all, []), groups[1:])
            members[k] = calibration + final
    prices, ranks, t = ensemble(cal, groups[1], members)
    print("Threshold", t)
    if args.validate:
        print(json.dumps(score(targets, prices), indent=2))
    else:
        if args.output.resolve() in [
            (args.data_dir / f"{s}.csv").resolve() for s in ("train", "val", "test")
        ]:
            raise ValueError("Output would replace an input")
        args.output.parent.mkdir(exist_ok=True, parents=True)
        tmp = args.output.with_suffix(".csv.tmp")
        write_answer(tmp, targets, prices, ranks)
        tmp.replace(args.output)
        print(len(prices), "rows, SHA256", digest(args.output))


if __name__ == "__main__":
    main()
