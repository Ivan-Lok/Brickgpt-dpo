"""Small JSONL helpers. (AI-generated boilerplate; see AI_USE_LOG.md)"""
import json
from pathlib import Path
from typing import Iterable, Iterator


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: str | Path, row: dict) -> None:
    """Append one row and flush, so a crashed/killed spot instance loses at most one row."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def done_keys(path: str | Path, key: str = "uid") -> set:
    """Keys already written, so a rerun resumes instead of redoing work."""
    p = Path(path)
    return {r[key] for r in read_jsonl(p)} if p.exists() else set()
