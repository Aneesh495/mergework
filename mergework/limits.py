"""Run bounds for token-lab work that can otherwise fail partway through."""
from dataclasses import dataclass
from pathlib import Path
import os
import time

from .files import bounded, require


@dataclass(frozen=True)
class Limits:
    storage: int = 5_000_000_000
    machine: int = 400_000_000_000
    elapsed: int = 900

    def validate(self):
        bounded(self.storage, 1, 5_000_000_000)
        bounded(self.machine, 1, 400_000_000_000)
        bounded(self.elapsed, 1, 3600)


class Guard:
    def __init__(self, root, limits=Limits()):
        self.root = Path(root).resolve()
        limits.validate()
        self.limits = limits
        self.start = time.monotonic()

    def check(self, reserve=0):
        bounded(reserve, 0, self.limits.storage)
        elapsed = time.monotonic() - self.start
        require(elapsed < self.limits.elapsed, "runtime limit reached", "budget")
        storage = sum(p.stat().st_blocks * 512 for p in self.root.rglob("*")
                      if not p.is_symlink() and p.is_file())
        fs = os.statvfs(self.root)
        used = (fs.f_blocks - fs.f_bfree)*fs.f_frsize
        require(storage + reserve <= self.limits.storage, "storage budget exhausted", "budget")
        require(used + reserve <= self.limits.machine, "machine storage budget exhausted", "budget")
        return dict(project=storage, volume=used, reserve=reserve, elapsed_s=elapsed)
