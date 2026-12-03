"""Weight identity for the local Hugging Face safetensors loader.

Leaves are canonical UTF-8 JSON {path, sha256, size}, ordered by the UTF-8
bytes of their POSIX relative paths. SHA-256 leaf and branch prefixes and the
tree shape follow RFC 9162 section 2.1.1. The signed measurement also covers
the index and loader metadata alongside the weight root.
"""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import stat


ALGORITHM = "aiac-weights-rfc9162-sha256-v1"
INDEX = "model.safetensors.index.json"
METADATA = {
    INDEX, "config.json", "generation_config.json", "tokenizer_config.json",
    "tokenizer.json", "tokenizer.model", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja",
}
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_MAX_HEADER = 16 * 1024 * 1024


def _unique_keys(pairs):
    document = {}
    for key, value in pairs:
        if key in document:
            raise ValueError(f"duplicate JSON key: {key}")
        document[key] = value
    return document


def _object(data):
    document = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    if not isinstance(document, dict) or not document:
        raise ValueError("expected nonempty JSON object")
    return document


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _raise(error):
    raise error


def _inventory(root_fd):
    files = {}
    for parent, directories, names, fd in os.fwalk(
            ".", dir_fd=root_fd, follow_symlinks=False, onerror=_raise):
        directories[:] = [d for d in directories if d not in {".git", ".cache"}]
        for name in directories:
            if not stat.S_ISDIR(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                raise ValueError(f"symlink directory in model: {name}")
        for name in names:
            relative = (Path(parent) / name).as_posix()
            if relative.endswith((".bin", ".pt", ".pth", ".ckpt", ".gguf")):
                raise ValueError(f"unsupported alternative weights: {relative}")
            if relative not in METADATA and not relative.endswith(".safetensors"):
                continue
            if "\\" in relative or not relative.isprintable():
                raise ValueError(f"unsafe model path: {relative!r}")
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"expected regular model file: {relative}")
            files[relative] = _identity(info)
    if "config.json" not in files:
        raise ValueError("missing config.json")
    return files


def _open_input(root_fd, name):
    parts = Path(name).parts
    with ExitStack() as stack:
        parent = root_fd
        for part in parts[:-1]:
            parent = os.open(part, _DIRECTORY, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        return os.fdopen(fd, "rb")


def _tree(leaves):
    if len(leaves) == 1:
        return leaves[0]
    split = 1 << ((len(leaves) - 1).bit_length() - 1)
    return hashlib.sha256(b"\x01" + _tree(leaves[:split]) + _tree(leaves[split:])).digest()


def _record_leaf(record):
    raw = json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(b"\x00" + raw).digest()


def merkle_root(records):
    """Hash a nonempty sequence of unique weight records in canonical filename order."""
    ordered = sorted(records, key=lambda record: record["path"].encode("utf-8"))
    if not ordered or len({r["path"] for r in ordered}) != len(ordered):
        raise ValueError("expected nonempty unique weight paths")
    return _tree([_record_leaf(r) for r in ordered]).hex()


def _read_file(root_fd, name, initial, snapshot_dir):
    digest = hashlib.sha256()
    weight = name.endswith(".safetensors")
    document = None
    with ExitStack() as stack:
        src = stack.enter_context(_open_input(root_fd, name))
        if _identity(os.fstat(src.fileno())) != initial:
            raise ValueError(f"model changed before scan: {name}")
        dst = None
        if snapshot_dir is not None:
            target = snapshot_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            dst = stack.enter_context(target.open("xb"))

        def consume(data):
            digest.update(data)
            if dst is not None:
                dst.write(data)

        if weight:
            prefix = src.read(8)
            size = int.from_bytes(prefix, "little")
            if len(prefix) != 8 or not 2 <= size <= min(_MAX_HEADER, initial[2] - 8):
                raise ValueError(f"invalid safetensors header length: {name}")
            header = src.read(size)
            consume(prefix)
            consume(header)
            document = _object(header)
            document.pop("__metadata__", None)
            if not document:
                raise ValueError(f"empty safetensors shard: {name}")
        elif name in {INDEX, "config.json"}:
            if initial[2] > _MAX_HEADER:
                raise ValueError(f"oversized model descriptor: {name}")
            raw = src.read(_MAX_HEADER + 1)
            consume(raw)
            document = _object(raw)
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            consume(block)
        if src.tell() != initial[2] or _identity(os.fstat(src.fileno())) != initial:
            raise ValueError(f"model changed during scan: {name}")
    return {"path": name, "size": initial[2], "sha256": digest.hexdigest()}, document


def measure(model_root, *, snapshot_dir=None):
    """Read all weight bytes once and optionally copy those bytes into a private, empty snapshot."""
    model_root = Path(model_root)
    if snapshot_dir is not None:
        snapshot_dir = Path(snapshot_dir)
        if (snapshot_dir.is_symlink() or snapshot_dir.resolve().is_relative_to(model_root.resolve())
                or any(snapshot_dir.iterdir())):
            raise ValueError("snapshot needs a separate empty directory")
    index = None
    actual_map = {}
    weights = []
    metadata = []
    root_fd = os.open(model_root, _DIRECTORY)
    try:
        before = _inventory(root_fd)
        for name in sorted(before, key=lambda value: value.encode("utf-8")):
            record, document = _read_file(root_fd, name, before[name], snapshot_dir)
            if name.endswith(".safetensors"):
                for tensor in document:
                    if tensor in actual_map:
                        raise ValueError(f"duplicate tensor across weight shards: {tensor}")
                    actual_map[tensor] = name
                weights.append(record)
            else:
                metadata.append(record)
                if name == INDEX:
                    index = document
        if before != _inventory(root_fd):
            raise ValueError("model files changed during scan")
    finally:
        os.close(root_fd)
    if not weights:
        raise ValueError("missing model weights")
    if index is None:
        if len(weights) != 1 or weights[0]["path"] != "model.safetensors":
            raise ValueError("sharded model needs a matching safetensors index")
    elif index.get("weight_map") != actual_map:
        raise ValueError("safetensors index disagrees with shards")
    return {
        "algorithm": ALGORITHM, "root": merkle_root(weights),
        "file_count": len(weights), "byte_count": sum(item["size"] for item in weights),
        "files": weights, "metadata": metadata,
    }
