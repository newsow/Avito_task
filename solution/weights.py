"""Download only public, revision-pinned model files, never any project data."""

import hashlib
import shutil
import time
from pathlib import Path
from urllib.request import urlopen

BASE_MODEL = "ai-forever/ruBert-base"
BASE_REVISION = "05f37a2ca9e333fd18f30cd0c96c68d274793c69"
CACHE = Path("work/models")
BASE_FOLDER = CACHE / BASE_REVISION
BASE_FILES = {
    "config.json": "e345c56d236029c22193f7c9ca7d73c28ba9b11c",
    "vocab.txt": "77c387fcb3534a739615ef9832b4ca1b054193ab",
    "pytorch_model.bin": "6ab6521e029933cfd0731798544bf7d51876905752e760919c94e5eb4e37f851",
}


def verify(path, expected):
    with path.open("rb") as f:
        if len(expected) == 40:  # Git object ID for non-LFS metadata
            actual = hashlib.sha1(
                f"blob {path.stat().st_size}\0".encode() + f.read()
            ).hexdigest()
        else:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Digest mismatch for {path.name}")


ROBERTA_FILES = {
    "config.json": "1bc9499cf09ba05af5a908da6ddf9e680a72f35b644249cf34e70ec6cf155861",
    "vocab.json": "94a07892e0d499b4b025bc53e414c958b4cc7716f8a6edb9bbb9aee9d98f8817",
    "merges.txt": "61f573509477d178c8c2536b4d4ad70124a9569fdd216745959a0d0ea94beb7e",
    "pytorch_model.bin": "291a66f96b85b5bde71c438b32833ec54884bf1d87b216950bbec30b9dcf407d",
}
ROBERTA_REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"
ROBERTA_FOLDER = CACHE / ROBERTA_REVISION


XLM_REVISION = "c23d21b0620b635a76227c604d44e43a9f0ee389"
XLM_FILES = {
    "config.json": "ec7c3a99c58a38ebb702a2297f1c4586944e841b5eb29d201ff87e0f9c9abe0e",
    "model.safetensors": "2dfa19f172412917cab174da04b46e2134811b723666965fd0aabd97caa6e23b",
    "tokenizer.json": "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
}


def fetch(base):
    if base == "xlm":
        folder, model, revision, files = (
            CACHE / XLM_REVISION,
            "FacebookAI/xlm-roberta-large",
            XLM_REVISION,
            XLM_FILES,
        )
    elif base:
        folder, model, revision, files = (
            BASE_FOLDER,
            BASE_MODEL,
            BASE_REVISION,
            BASE_FILES,
        )
    else:
        folder, model, revision, files = (
            ROBERTA_FOLDER,
            "ai-forever/ruRoberta-large",
            ROBERTA_REVISION,
            ROBERTA_FILES,
        )
    folder.mkdir(parents=True, exist_ok=True)
    root = f"https://huggingface.co/{model}/resolve/{revision}"
    for name, digest in files.items():
        path = folder / name
        for attempt in range(3):
            try:
                if not path.is_file():
                    tmp = path.with_suffix(".part")
                    with (
                        urlopen(f"{root}/{name}", timeout=90) as response,
                        tmp.open("wb") as stream,
                    ):
                        shutil.copyfileobj(response, stream)
                    verify(tmp, digest)
                    tmp.replace(path)
                else:
                    verify(path, digest)
                print(name, path.stat().st_size, digest, flush=True)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
