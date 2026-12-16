"""Fetch pinned tokenizer files or assemble release assets during a private build."""
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from solution import weights


def download(url, dest, expected, token=None):
    for attempt in range(5):
        try:
            request = Request(url)
            if token:
                request.add_unredirected_header("Authorization", f"Bearer {token}")
                request.add_unredirected_header("Accept", "application/octet-stream")
            with urlopen(request, timeout=120) as src, dest.open("wb") as stream:
                shutil.copyfileobj(src, stream, length=1024**2)
            weights.verify(dest, expected)
            return
        except (OSError, ValueError) as exc:
            if attempt == 4:
                status = getattr(exc, "code", type(exc).__name__)
                raise RuntimeError(f"Failed to verify {dest.name} ({status})") from None
            time.sleep(2**attempt)


def tokenizers():
    for model, rev, files in [
        (weights.BASE_MODEL, weights.BASE_REVISION, weights.BASE_FILES),
        ("ai-forever/ruRoberta-large", weights.ROBERTA_REVISION, weights.ROBERTA_FILES),
        ("FacebookAI/xlm-roberta-large", weights.XLM_REVISION, weights.XLM_FILES),
    ]:
        dest = weights.CACHE / rev
        dest.mkdir(parents=True, exist_ok=True)
        for name, sha in files.items():
            if name.endswith((".bin", ".safetensors")):
                continue
            url = f"https://huggingface.co/{model}/resolve/{rev}/{name}"
            download(url, dest / name, sha)


def checkpoints():
    token = Path("/run/secrets/github_token").read_text().strip()
    url = "https://api.github.com/repos/newsow/Avito_task/releases/tags/weights-n3"
    req = Request(url)
    req.add_unredirected_header("Authorization", f"Bearer {token}")
    with urlopen(req, timeout=30) as f:
        assets = {x["name"]: x["id"] for x in json.load(f)["assets"]
                  if x["state"] == "uploaded"}
    out = Path("checkpoints")
    out.mkdir(exist_ok=True)
    manifest = json.loads(Path("container/weights.json").read_text())
    with ThreadPoolExecutor(4) as pool:
        for name, spec in manifest.items():
            jobs = []
            for part, sha in spec["parts"].items():
                url = f"https://api.github.com/repos/newsow/Avito_task/releases/assets/{assets[part]}"
                jobs.append((out / part, pool.submit(download, url, out / part, sha, token)))
            with (out / name).open("wb") as full:
                for part, job in jobs:
                    job.result()
                    with part.open("rb") as stream:
                        shutil.copyfileobj(stream, full, length=1024**2)
                    part.unlink()
            weights.verify(out / name, spec["sha256"])
            print("Verified", name, flush=True)


if __name__ == "__main__":
    checkpoints() if "--weights" in sys.argv else tokenizers()
