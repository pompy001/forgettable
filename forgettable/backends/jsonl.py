"""JSONLines backend — file-based persistence that survives process restarts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import List, Union

from forgettable.backends.base import AbstractBackend
from forgettable.unit import MemoryUnit


class JSONLinesBackend(AbstractBackend):
    """
    Persists memories as one JSON object per line in a .jsonl file.

    Writes are atomic: data is written to a temp file then renamed,
    so a crash mid-write never corrupts the existing store.

    Parameters
    ----------
    path : str or Path
        File path for the .jsonl store. Created if it does not exist.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, memories: List[MemoryUnit]) -> None:
        # Atomic write: temp file → rename
        fd, tmp_path = tempfile.mkstemp(
            dir=self.path.parent,
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for m in memories:
                    f.write(json.dumps(m.to_dict(), ensure_ascii=False) + "\n")
            os.replace(tmp_path, self.path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def load(self) -> List[MemoryUnit]:
        if not self.path.exists():
            return []
        memories = []
        with self.path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    memories.append(MemoryUnit.from_dict(d))
                except (json.JSONDecodeError, KeyError, ValueError):
                    # Corrupt line — skip and continue; don't lose all memories
                    import warnings
                    warnings.warn(
                        f"forgettable: skipping corrupt line {line_no} in {self.path}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        return memories

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
