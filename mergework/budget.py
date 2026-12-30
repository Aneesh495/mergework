"""Choose a feasible append-only prefix on an explicit calibration split."""
from dataclasses import dataclass

from .encode import encode
from .files import bounded, require
from .train import bpe, replace
from .vocab import BASE, MAX_SIZE
from .model import DIM


@dataclass(frozen=True)
class Budget:
    max_size: int
    max_tokens: int
    max_repairs: int
    max_embedding_bytes: int

    def validate(self, base):
        bounded(self.max_size, len(base.pieces), MAX_SIZE)
        bounded(self.max_tokens, 0, 524288)
        bounded(self.max_repairs, 0, 8192)
        bounded(self.max_embedding_bytes, 0, MAX_SIZE * DIM * 8)


def schedule(base, train, calibration, budget):
    """Take a prefix of learned rules. Each new rule can only remove boundaries."""
    budget.validate(base)
    require(base.algorithm == "bpe", "budget planner requires BPE")
    require(not (calibration.counts.keys() & train.counts.keys()), "calibration overlaps training")
    capacity = min(budget.max_size, len(base.pieces) + budget.max_embedding_bytes//(DIM * 8))
    candidate = bpe(train, capacity, base=base)
    rows = {raw: encode(base, raw) for raw in calibration.counts}
    total = sum(len(ids) * calibration.counts[raw] for raw, ids in rows.items())
    selected = base
    curve = [dict(size=len(base.pieces), tokens=total, repairs=0, embedding_bytes=0)]
    altered = set()
    for pair in candidate.merges[len(base.merges):]:
        rank = len(selected.pieces)
        for raw, ids in rows.items():
            changed = replace(ids, pair, rank)
            if len(changed) != len(ids):
                altered.add(raw)
                total -= (len(ids)-len(changed)) * calibration.counts[raw]
                rows[raw] = changed
        repairs = sum(calibration.counts[raw] for raw in altered)
        if repairs > budget.max_repairs:
            break
        selected = selected.append(*pair)
        curve.append(dict(size=rank+1, tokens=total, repairs=repairs,
                          embedding_bytes=(rank+1-len(base.pieces))*DIM*8))
    require(curve[-1]["tokens"] <= budget.max_tokens,
            "no prefix meets the token and repair budgets", "budget")
    feasible = [point for point in curve if point["tokens"] <= budget.max_tokens]
    best = min(feasible, key=lambda point: (point["tokens"], point["size"]))
    prefix = base
    for pair in candidate.merges[len(base.merges):best["size"]-BASE]:
        prefix = prefix.append(*pair)
    return prefix, dict(chosen=best, curve=curve, training=train.fingerprint,
                        calibration=calibration.fingerprint)
