"""事后核对题型及路径，对比图谱执行与数据标签。"""

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from hop.corpus import Row
from hop.decision import Decision, decide
from hop.graph import Graph, Route
from hop.learn import Model, Pool, Rules

from .metrics import Outcome, frequency_at_coverage, score, summary


def labels(folder: Path, split: str) -> Iterator[Route]:
    for h in (2, 3):
        path = folder / f"{h}-hop" / f"qa_{split}_qtype.txt"
        for line in path.read_text(encoding="utf8").splitlines():
            yield tuple(line.split("_to_"))


def training_truth(folder: Path, pool: Pool) -> dict[str, Route]:
    truth: dict[str, Route] = {}
    ordered = sorted(
        (r for rows in pool.values() for r in rows), key=lambda r: (r.hops, r.line)
    )
    for row, gold in zip(ordered, labels(folder, "train"), strict=True):
        if truth.setdefault(row.plain, gold) != gold:
            raise ValueError("一个原题模板有多个标注题型")
    return truth


def probe(
    graph: Graph, rules: Rules, rows: list[Row], plain: bool = False
) -> list[Outcome]:
    return [
        score(
            decide(graph, r.topic, rules.get(r.plain if plain else r.rewritten, {})), r
        )
        for r in rows
    ]


def diagnose(d: Decision, label: Route, row: Row, graph: Graph) -> dict[str, bool]:
    gold = graph.execute(row.topic, label)
    return {
        "oracle_exact": gold == row.answers,
        "in_candidates": any(a.route == label for a in d.attempts),
        "full_route": bool(d.viable) and d.viable[0].route == label,
        "lucky": bool(d.viable)
        and d.viable[0].route != label
        and d.viable[0].answers == row.answers,
        "consensus_violated": gold == row.answers
        and any(a.route == label for a in d.attempts)
        and bool(d.answer)
        and d.answer != row.answers,
    }


def report(
    graph: Graph, model: Model, rows: list[Row], gold: list[Route]
) -> tuple[dict[str, object], list[Outcome]]:
    outcomes: list[Outcome] = []
    diag: Counter[str] = Counter()
    for r, label in zip(rows, gold, strict=True):
        d = decide(graph, r.topic, model.rewritten.get(r.rewritten, {}))
        diag.update(diagnose(d, label, r, graph))
        outcomes.append(score(d, r))
    plain = probe(graph, model.plain, rows, True)
    matched = list(zip(rows, outcomes, strict=True))
    cuts = {
        "all": outcomes,
        "vanilla": plain,
        "two": [x for r, x in matched if r.hops == 2],
        "three": [x for r, x in matched if r.hops == 3],
        "collision": [x for x in outcomes if x.paths > 1],
        "changed": [x for r, x in matched if r.plain != r.rewritten],
    }
    result: dict[str, object] = {k: summary(v) for k, v in cuts.items()}
    target = sum(x.distinct == 1 for x in outcomes)
    result["frequency"] = frequency_at_coverage(outcomes, target)
    result["diagnostic"] = dict(diag)
    result["unique_forms"] = len({r.rewritten for r in rows})
    result["unique_entities"] = len({r.topic for r in rows})
    result["wins"] = sum(r.full and not r.text for r in outcomes)
    result["losses"] = sum(not r.full and r.text for r in outcomes)
    return result, outcomes
