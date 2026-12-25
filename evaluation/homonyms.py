"""名称相同不等于节点相同。独立检查逐步按字面去环的副作用。"""

from itertools import pairwise
from pathlib import Path

from hop.corpus import pairs
from hop.graph import Graph, Route

from .audit import labels


def reject_all_repeats(graph: Graph, topic: str, route: Route) -> set[str]:
    stage = {topic}
    for left, right in pairwise(route):
        stage = set().union(*(graph.neighbors(k, left, right) for k in stage))
        stage.discard(topic)
    return stage


def inspect(graph: Graph, data: Path, split: str) -> dict[str, int]:
    """诊断时给两种实现相同标注路径，排除学习、排序和拒答的影响。"""
    prior = final = n = 0
    for row, path in zip(pairs(data, split), labels(data, split), strict=True):
        n += 1
        prior += int(reject_all_repeats(graph, row.topic, path) != row.answers)
        final += int(graph.execute(row.topic, path) != row.answers)
    return {"n": n, "all_steps_errors": prior, "from_second_errors": final}
