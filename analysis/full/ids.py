"""Stable identifiers and seeds (runbook Part Five). Never use Python's built-in hash(): it changes per process."""

from __future__ import annotations

import hashlib
import json
import os

DATASET_NAMESPACE = "arl-representation-v1"


def stable_digest(*parts: object) -> str:
    text = "|".join([DATASET_NAMESPACE, *[str(p) for p in parts]])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_seed(*parts: object) -> int:
    return int(stable_digest(*parts)[:16], 16)


def prompt_id(dataset: str, env_seed: int, x: int, y: int, direction: int, variant: str) -> str:
    return f"{dataset}_{stable_digest(dataset, env_seed, x, y, direction, variant)[:20]}"


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def atomic_write_text(path: str, text: str) -> None:
    """Write to a sibling temp file, flush + fsync, then rename (runbook Part Two, rule 8)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_jsonl(path: str, rows) -> str:
    """Canonical JSONL (sorted keys, compact, trailing newline); returns the file's SHA-256."""
    atomic_write_text(path, "".join(canonical_json(r) + "\n" for r in rows))
    return sha256_file(path)


def write_json(path: str, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
