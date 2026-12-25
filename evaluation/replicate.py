"""统一采样种子，按相同原题组和相同首样本做配对对照。"""

from collections.abc import Iterator

from hop.corpus import Row
from hop.graph import Graph, Route
from hop.learn import SEED, Pool, learn
from hop.selection import Method

from .audit import probe
from .metrics import Score, summary

SEEDS = (SEED, 17, 29, 43, 59, 71, 83, 97, 101, 113)
METHODS: tuple[Method, ...] = ("one", "random", "feasible", "active")


def repeat(
    graph: Graph, pool: Pool, rows: list[Row], truth: dict[str, Route]
) -> Iterator[dict[str, int | float | str | None]]:
    for seed in SEEDS:
        for method in METHODS:
            model = learn(pool, graph, method, seed)
            values = probe(graph, model.rewritten, rows)
            paths = model.paths
            quality: Score = {
                "unique": sum(len(v) == 1 for v in paths.values()),
                "unique_correct": sum(v == (truth[k],) for k, v in paths.items()),
                "includes_true": sum(truth[k] in v for k, v in paths.items()),
            }
            yield {
                "method": method,
                "seed": seed,
                "labels": model.labeled,
                **quality,
                **summary(values),
            }
