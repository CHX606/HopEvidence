"""从预先乱序的同一原句组中选标签。打分函数仅接收实体名，不接收答案。"""

import random
from collections import Counter
from typing import Literal

from .corpus import Row
from .graph import ROUTES, Graph, Route

Method = Literal["one", "random", "active", "feasible"]
CANDIDATES = 32


def rank_outputs(graph: Graph, topic: str, routes: tuple[Route, ...]) -> int:
    """有序路径对中答案集合不同的对数。候选之间共有同一个分母。"""
    counts = Counter(graph.execute(topic, path) for path in routes)
    return len(routes) ** 2 - sum(n * n for n in counts.values())


def matches(graph: Graph, row: Row, routes: tuple[Route, ...]) -> tuple[Route, ...]:
    return tuple(
        path for path in routes if graph.execute(row.topic, path) == row.answers
    )


def feasible(
    graph: Graph, pool: list[Row], routes: tuple[Route, ...]
) -> tuple[Route, ...]:
    n = {r: sum(bool(graph.execute(x.topic, r)) for x in pool) for r in routes}
    best = max(n.values())
    return tuple(r for r in routes if n[r] == best)


def select(
    graph: Graph, rows: list[Row], method: Method, seed: int
) -> tuple[tuple[Route, ...], int]:
    order = list(range(len(rows)))
    random.Random(f"{seed}:{rows[0].plain}").shuffle(order)
    routes = matches(graph, rows[order[0]], ROUTES)
    pool = [rows[i] for i in order[1 : CANDIDATES + 1]]
    if method == "one" or not pool or len(routes) == 1:
        return routes, 1
    if method == "feasible":
        return (feasible(graph, pool, routes) if routes else ()), 1
    remaining = routes or ROUTES
    if method == "active":
        row = max(pool, key=lambda sample: rank_outputs(graph, sample.topic, remaining))
    else:
        row = pool[0]
    return matches(graph, row, remaining), 2
