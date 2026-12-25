"""电影关系图。每一步都保留角色，防止片名与人名同名时串边。"""

from collections import defaultdict
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path

ROLES = {"starred_actors": "actor", "directed_by": "director", "written_by": "writer"}
FIELDS = {
    **ROLES,
    "release_year": "year",
    "in_language": "language",
    "has_genre": "genre",
}
MOVIE = "movie"
Edge = tuple[str, str, str]
Route = tuple[str, ...]
EMPTY: frozenset[str] = frozenset()


def grammar() -> tuple[Route, ...]:
    """三类人物、六类属性组成 3 + 18 + 18 条候选，不读数据集题型。"""
    from_movie = [(MOVIE, role, MOVIE) for role in ROLES.values()]
    from_name = [
        (role, MOVIE, value) for role in ROLES.values() for value in FIELDS.values()
    ]
    three = [path + (value,) for path in from_movie for value in FIELDS.values()]
    return tuple(sorted(from_movie + from_name + three))


ROUTES = grammar()


def read_edges(path: Path) -> list[Edge]:
    rows: set[Edge] = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            movie, rel, value = line.rstrip("\r\n").split("|")
            if rel in FIELDS:
                rows.add((movie, FIELDS[rel], value))
    return sorted(rows)


class Graph:
    def __init__(self, triples: Iterable[Edge]) -> None:
        index: dict[Edge, set[str]] = defaultdict(set)
        for movie, field, value in triples:
            index[movie, MOVIE, field].add(value)
            if field in ROLES.values():
                index[value, field, MOVIE].add(movie)
        self.index = {k: frozenset(v) for k, v in index.items()}

    def neighbors(self, start: str, source: str, target: str) -> frozenset[str]:
        return self.index.get((start, source, target), EMPTY)

    def execute(self, start: str, route: Route) -> frozenset[str]:
        frontier = frozenset([start])
        for step, (origin, target) in enumerate(pairwise(route), 1):
            frontier = frozenset(
                node
                for old in frontier
                for node in self.neighbors(old, origin, target)
                if step == 1 or node != start
            )
            if not frontier:
                break
        return frontier

    def witnesses(self, start: str, route: Route) -> dict[str, tuple[str, ...]]:
        """为每个终点保留一条确定的见证，不枚举到同一终点的全部链。"""
        traces: dict[str, tuple[str, ...]] = {start: (start,)}
        for step, (origin, target) in enumerate(pairwise(route), 1):
            new: dict[str, tuple[str, ...]] = {}
            for old in sorted(traces):
                candidates = self.neighbors(old, origin, target)
                for node in candidates if step == 1 else candidates - {start}:
                    new.setdefault(node, traces[old] + (node,))
            traces = new
        return traces
