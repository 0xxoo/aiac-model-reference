"""Generate a weight reference from a public Hugging Face model commit."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

from model_merkle import METADATA, measure


HUB = "https://huggingface.co"


def download_file(url, destination, entry):
    size = entry["size"]
    if not isinstance(size, int) or size < 0:
        raise ValueError(f"invalid size for {entry['rfilename']}")
    if entry.get("lfs"):
        expected = entry["lfs"]["sha256"]
        digest = hashlib.sha256()
    else:
        expected = entry["blobId"]
        digest = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=120) as src, destination.open("xb") as dst:
        total = 0
        while chunk := src.read(4 * 1024 * 1024):
            total += len(chunk)
            if total > size:
                raise ValueError(f"download exceeds declared size for {entry['rfilename']}")
            digest.update(chunk)
            dst.write(chunk)
    if total != size or digest.hexdigest() != expected:
        raise ValueError(f"download differs from pinned commit for {entry['rfilename']}")


def generate(repo_id, revision):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id, flags=re.ASCII) or any(
        part in {".", ".."} for part in repo_id.split("/")
    ):
        raise ValueError("expected a Hugging Face model repository in owner/name form")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision must be a lowercase 40-character commit SHA")
    api = f"{HUB}/api/models/{repo_id}/revision/{revision}?blobs=true"
    with urlopen(api, timeout=60) as response:
        info = json.load(response)
    if info["sha"] != revision:
        raise ValueError("Hugging Face returned a different revision")
    with tempfile.TemporaryDirectory(prefix="model-reference-") as directory:
        model = Path(directory)
        for entry in info["siblings"]:
            name = entry["rfilename"]
            if name not in METADATA and not name.endswith(".safetensors"):
                continue
            path = PurePosixPath(name)
            if (path.is_absolute() or path.as_posix() != name or ".." in path.parts
                    or ".cache" in path.parts or ".git" in path.parts
                    or "\\" in name or not name.isprintable()):
                raise ValueError(f"invalid model file path: {name!r}")
            url = f"{HUB}/{repo_id}/resolve/{revision}/{quote(name)}"
            download_file(url, model / path, entry)
        measurement = measure(model)
    return {"repo_id": repo_id, "revision": revision, "measurement": measurement}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, default=Path("model-reference.json"))
    args = parser.parse_args()
    reference = generate(args.repo_id, args.revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / "model-reference.json"
        with temporary.open("w", encoding="utf-8") as dst:
            json.dump(reference, dst, ensure_ascii=False, indent=2, sort_keys=True)
            dst.write("\n")
        os.replace(temporary, args.output)
    print(f"{args.repo_id}@{args.revision} {reference['measurement']['root']}")


if __name__ == "__main__":
    main()
