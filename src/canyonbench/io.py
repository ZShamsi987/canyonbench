"""File I/O helpers shared by every pipeline stage.

Writers are atomic (write to a temporary file in the destination directory,
then rename), so an interrupted run never leaves a truncated manifest or
prediction log behind. JSON output uses sorted keys, so reruns produce
byte-identical files that hash the same.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from canyonbench.exceptions import DataValidationError


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the hex SHA-256 of a file, read in chunks to bound memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: str | Path, text: str) -> None:
    """Write UTF-8 text so readers see either the old file or the complete new one.

    Parent directories are created as needed. Newlines are written unchanged.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_json(path: str | Path, value: Any) -> None:
    """Atomically write ``value`` as indented JSON with sorted keys."""
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def read_json(path: str | Path) -> Any:
    """Read a JSON file.

    Raises:
        DataValidationError: If the file cannot be read or is not valid JSON.
    """
    try:
        with Path(path).open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise DataValidationError(f"Could not read JSON {path}: {exc}") from exc


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield each object in a JSON Lines file, skipping blank lines.

    Raises:
        DataValidationError: If a line is not valid JSON or is not an object;
            the message gives the file and line number.
    """
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataValidationError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise DataValidationError(f"{path}:{line_number}: expected an object")
            yield value


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Atomically write rows as JSON Lines, one object per line with sorted keys."""
    text = "".join(json.dumps(dict(row), sort_keys=True) + "\n" for row in rows)
    atomic_write_text(path, text)


def write_csv(path: str | Path, rows: Iterable[Mapping[str, Any]], fields: list[str]) -> None:
    """Atomically write rows as CSV with the given column order.

    Keys not listed in ``fields`` are dropped; missing keys become empty cells.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
