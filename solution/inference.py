"""Offline inference with the five fixed checkpoints and F3 calibration."""
import argparse
import gc
import json
from pathlib import Path

from scipy.special import expit

from .calibration import decisions
from .data import Ranking, read_split
from .output import write_answer
from .run import digest, member, roberta_predictions

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "container"


def combine(rows, predictions, calibration):
    keys = calibration["keys"]
    if set(keys) != set(predictions):
        raise ValueError("Unexpected ensemble members")
    votes = [{} for _ in rows]
    for key in keys:
        center, scale, slope, bias = calibration["settings"][key]
        for row, group, options in zip(rows, predictions[key], votes, strict=True):
            for margin, span in group[:3]:
                text = span.validate(row)
                prob = float(expit((margin - center) / scale * slope + bias))
                previous = options.get(text, (0.0, None))[0]
                options[text] = (previous + prob / len(keys), span)
    ranks = []
    for options in votes:
        value, span = max(options.values(), key=lambda x: x[0], default=(0.0, None))
        ranks.append(Ranking(span, value, None, len(options)))
    return decisions(rows, ranks, calibration["threshold"]), ranks


def cpu_member(key, seed, size, rows, path):
    from safetensors.torch import load_file

    if key == "n4":
        from . import bert
        from .bert_data import Reader

        model = bert.Extractor(pretrained=False)
        model.load_state_dict(load_file(path))
        windows, _ = Reader(size).dataset(rows)
        result = []
        bert.infer(model, windows, rows, "cpu", top3=result)
        return result

    from . import roberta

    roberta.configure(key == "xlm")
    roberta.DEVICE = "cpu"
    roberta.initialize(seed, size, path)
    try:
        return roberta_predictions(roberta, rows)
    finally:
        del roberta.model, roberta.parameters
        roberta.DEVICE = "cuda"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("/data"))
    parser.add_argument("--output", type=Path, default=Path("/output/answer.csv"))
    parser.add_argument("--check", action="store_true", help="Verify model files and exit")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    cfg = json.loads((ROOT / "configs/final.json").read_text())
    calibration = json.loads((ASSETS / "calibration.json").read_text())
    manifest = json.loads((ASSETS / "weights.json").read_text())
    if list(cfg["members"]) != calibration["keys"]:
        raise ValueError("Calibration does not match model configuration")
    gpu = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    if not args.check:
        rows = read_split("test", args.data_dir)
        print("Device", "CUDA" if gpu else "CPU", flush=True)
    predictions = {}
    for key, (seed, size) in cfg["members"].items():
        path = ROOT / "checkpoints" / f"{key}.safetensors"
        if digest(path) != manifest[path.name]["sha256"]:
            raise ValueError(f"Incorrect weights for {key}")
        print("Verified", key, flush=True)
        if args.check:
            continue
        if gpu:
            predictions[key] = member(key, seed, size, [], [rows], path, True)
            torch.cuda.empty_cache()
        else:
            predictions[key] = cpu_member(key, seed, size, rows, path)
        gc.collect()
    if args.check:
        return
    prices, ranks = combine(rows, predictions, calibration)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.output.with_suffix(".csv.tmp")
    write_answer(tmp, rows, prices, ranks)
    tmp.replace(args.output)
    print(len(prices), "rows, SHA256", digest(args.output))


if __name__ == "__main__":
    main()
