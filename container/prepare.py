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
            out = Path("checkpoints")
    out.mkdir(exist_ok=True)
    manifest = json.loads(Path("container/weights.json").read_text())
    required = {name for model in manifest.values() for name in model["parts"]}
    for _ in range(40):
        with urlopen(req, timeout=30) as f:
            assets = {x["name"]: x["id"] for x in json.load(f)["assets"]
                      if x["state"] == "uploaded"}
        if required <= assets.keys():
            break
        print("Waiting for release assets", len(required - assets.keys()))
        time.sleep(20)
    else:
        raise RuntimeError("Release upload incomplete")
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
