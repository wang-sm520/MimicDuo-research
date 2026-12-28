#!/usr/bin/env python3
"""XMimic-style external wall-clock timer from subprocess launch to durable fsync'd checkpoints.

Modeled directly on XMimic v6 `tools/time_bones.py`:
  - Starts `t0 = time.monotonic_ns()` BEFORE spawning the training command.
  - Polls for atomic checkpoint files (`ckpt_XXXXXX.pt` or `ckpt_XXXXXX.npz`) in the run
    directory (and `<run_dir>/ckpt/` for PyTorch trainers).
  - Performs `os.fsync(file)` + `os.fsync(dir)` BEFORE reading the clock and hashing SHA-256.
  - Records every launch, checkpoint, and exit event durably into `<run_dir>/clock.jsonl`.

Usage:
    python tools/time_sidebranch.py <run_dir> -- <command ...>
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

CHECKPOINT = re.compile(r"^(?:ckpt_|it_)(\d+)\.(pt|npz)$")


def record(path: Path, t0: int) -> dict[str, object]:
    """Sync checkpoint file and its parent directory before reading the monotonic clock."""
    with path.open("rb") as f:
        os.fsync(f.fileno())
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        seconds = (time.monotonic_ns() - t0) * 1e-9
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    m = CHECKPOINT.fullmatch(path.name)
    assert m is not None
    return {
        "file": str(path.relative_to(path.parent.parent if path.parent.name == "ckpt" else path.parent)),
        "iteration": int(m.group(1)),
        "elapsed_s": round(seconds, 6),
        "sha256": digest.hexdigest(),
    }


def _scan_checkpoints(output: Path) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for d in (output, output / "ckpt"):
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if not p.is_file():
                continue
            m = CHECKPOINT.fullmatch(p.name)
            if m is not None:
                found.append((int(m.group(1)), p))
    found.sort(key=lambda item: (item[0], str(item[1])))
    return found


def measure(command: list[str], output: Path, poll_s: float = 0.05) -> int:
    """Measure process-launch-to-fsync wall-clock times conservatively (polling only adds time)."""
    output.mkdir(parents=True, exist_ok=True)
    clock_path = output / "clock.jsonl"
    if clock_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing {clock_path}")

    with clock_path.open("x", encoding="utf-8") as log:
        def append(**fields: object) -> None:
            print(json.dumps(fields, allow_nan=False), file=log, flush=True)
            os.fsync(log.fileno())

        append(event="launch", command=command, poll_s=poll_s, epoch_s=round(time.time(), 6))
        seen: set[Path] = set()
        t0 = time.monotonic_ns()
        with subprocess.Popen(command) as proc:
            while True:
                status = proc.poll()
                for _, path in _scan_checkpoints(output):
                    if path not in seen:
                        append(event="checkpoint", **record(path, t0))
                        seen.add(path)
                if status is not None:
                    break
                time.sleep(poll_s)
        total_s = (time.monotonic_ns() - t0) * 1e-9
        append(
            event="exit",
            elapsed_s=round(total_s, 6),
            returncode=int(status),
            checkpoints=len(seen),
        )
        if status == 0 and not seen:
            raise RuntimeError(f"Training exited 0 without any saved checkpoint in {output}")
        return int(status)


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    output = Path(argv[0]).resolve()
    rest = argv[1:]
    if rest[0] == "--":
        rest = rest[1:]
    if not rest:
        raise SystemExit("Expected command after <run_dir> [--]")
    return measure(rest, output)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
