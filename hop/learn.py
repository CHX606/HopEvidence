"""仅用原句分组、有限个答案集合与无标签配对关系学习路径。"""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .corpus import Row, pairs
from .download import DATA, LOCAL
from .graph import Graph, Route, read_edges
from .selection import Method, select

SEED = 202612
Rules = dict[str, Counter[Route]]
Pool = dict[str, list[Row]]


@dataclass(frozen=True)
class Model:
    plain: Rules
    rewritten: Rules
    paths: dict[str, tuple[Route, ...]]
    labeled: int


def group(rows: Iterable[Row]) -> Pool:
    pool: Pool = defaultdict(list)
    for row in rows:
        pool[row.plain].append(row)
    return dict(sorted(pool.items()))


def learn(
    pool: Pool, graph: Graph, method: Method = "active", seed: int = SEED
) -> Model:
    paths: dict[str, tuple[Route, ...]] = {}
    plain: Rules = defaultdict(Counter)
    rewritten: Rules = defaultdict(Counter)
    labeled = 0
    for key, rows in pool.items():
        winners, cost = select(graph, rows, method, seed)
        labeled += cost
        paths[key] = winners
        if winners:
            plain[key].update(winners)
            for row in rows:
                rewritten[row.rewritten].update(winners)
    return Model(dict(plain), dict(rewritten), paths, labeled)


def serialize(rules: Mapping[str, Counter[Route]]) -> str:
    raw = {k: {".".join(path): n for path, n in v.items()} for k, v in rules.items()}
    return json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load(path: Path) -> Rules:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        k: Counter({tuple(r.split(".")): v for r, v in counts.items()})
        for k, counts in raw.items()
    }


def main() -> None:
    model = learn(group(pairs(DATA, "train")), Graph(read_edges(DATA / "kb.txt")))
    LOCAL.mkdir(exist_ok=True)
    (LOCAL / "model.json").write_text(serialize(model.rewritten), encoding="utf-8")
    print(
        f"使用 {model.labeled} 个训练答案集，学得 {len(model.rewritten)} 个改写句式。"
    )


if __name__ == "__main__":
    main()
