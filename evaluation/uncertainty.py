"""以规范化后的改写句式为抽样单元，避免把同一句式下的题当作独立样本。"""

from collections import defaultdict

import numpy as np

from hop.corpus import Row

from .metrics import Outcome


def paired_intervals(
    rows: list[Row], outcomes: list[Outcome], seed: int
) -> dict[str, list[float]]:
    groups: dict[str, list[int]] = defaultdict(lambda: [0] * 5)
    for row, result in zip(rows, outcomes, strict=True):
        stats = groups[row.rewritten]
        stats[0] += 1
        stats[1] += int(result.full) - int(result.text)
        stats[2] += int(result.full) - int(result.first)
        stats[3] += int(result.viable > 1 and result.distinct == 1)
        stats[4] += int(result.distinct == 1)
    matrix = np.array(list(groups.values()), dtype=np.int64)
    rng = np.random.default_rng(seed)
    n = len(matrix)
    sampled = []
    for _ in range(100):
        totals = matrix[rng.integers(n, size=(100, n))].sum(axis=1)
        sampled.append(totals[:, 1:] / totals[:, :1])
    bounds = np.quantile(np.concatenate(sampled), [0.025, 0.975], axis=0)
    keys = ("full_minus_text", "full_minus_first", "added_coverage", "coverage")
    return {k: bounds[:, i].tolist() for i, k in enumerate(keys)}
