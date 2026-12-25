"""固定训练好的规则，干预测试时可见的事实，或隔离测试句式后重新训练。"""

import hashlib
import random
from bisect import bisect_left
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]

from hop.corpus import Row
from hop.decision import decide
from hop.graph import Edge, Graph
from hop.learn import Pool, Rules, group, learn

from .audit import probe
from .classifier import predict
from .metrics import Outcome, Score, score, summary


def counts_by_size(rows: list[Row], outcomes: list[Outcome]) -> dict[str, int]:
    """按完整参考集合的元素数分组。只在预测完成后做这项事后诊断。"""
    groups: Counter[str] = Counter()
    for row, outcome in zip(rows, outcomes, strict=True):
        size = len(row.answers)
        bucket = bisect_left((1, 5, 10, 20), size)
        name = ("1", "2to5", "6to10", "11to20", "over20")[bucket]
        groups[f"n_{name}"] += 1
        groups[f"accepted_{name}"] += int(outcome.distinct == 1)
        groups[f"wrong_{name}"] += int(outcome.distinct == 1 and not outcome.full)
    return dict(sorted(groups.items()))


def damage(
    graph: Graph, rules: Rules, rows: list[Row], previous: list[Outcome]
) -> Score:
    changed: list[Outcome] = []
    missing = errors = resolved = resolved_bad = 0
    total_f1 = 0.0
    for row, old in zip(rows, previous, strict=True):
        decision = decide(graph, row.topic, rules.get(row.rewritten, {}))
        outcome = score(decision, row)
        changed.append(outcome)
        if decision.answer:
            total_f1 += outcome.f1
            errors += int(not outcome.full)
            missing += int(decision.answer < row.answers)
            resolved += int(old.distinct > 1)
            resolved_bad += int(old.distinct > 1 and not outcome.full)
    accepted = sum(r.distinct == 1 for r in changed)
    return {
        **summary(changed),
        "accepted_f1": total_f1 / accepted if accepted else None,
        "only_omissions": missing,
        "with_extras": errors - missing,
        "was_conflict": resolved,
        "was_conflict_wrong": resolved_bad,
        **counts_by_size(rows, changed),
    }


def omissions(
    edges: list[Edge], rules: Rules, rows: list[Row], previous: list[Outcome], seed: int
) -> list[Score]:
    shuffled = edges.copy()
    random.Random(seed).shuffle(shuffled)
    result: list[Score] = []
    for pct in (1, 5, 10):
        lost = len(edges) * pct // 100
        graph = Graph(shuffled[lost:])
        data = damage(graph, rules, rows, previous)
        result.append({"seed": seed, "pct": pct, "removed": lost, **data})
    return result


def fold(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 5


def nearest(rules: Rules, queries: list[Row]) -> Rules:
    known = sorted(rules)
    missing = sorted({r.rewritten for r in queries})
    if not set(known).isdisjoint(missing):
        raise ValueError("训练库中包含留出句式")
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    corpus = vectorizer.fit_transform(known)
    similarity = (vectorizer.transform(missing) @ corpus.T).toarray()
    indices = np.argmax(similarity.round(12), axis=1)
    return {q: rules[known[i]] for q, i in zip(missing, indices, strict=True)}


def assignments(pool: Pool) -> list[tuple[Row, int, int]]:
    return [(r, fold(r.plain), fold(r.rewritten)) for rr in pool.values() for r in rr]


def holdout(pool: Pool, graph: Graph, rows: list[Row]) -> dict[str, object]:
    """每折同时移除原句或改写命中该折的训练对，对比近邻与分类器。"""
    details: list[Score] = []
    outcomes: list[Outcome] = []
    top_results: list[Outcome] = []
    positive_results: list[Outcome] = []
    strict = 0
    in_train = assignments(pool)
    for idx in range(5):
        training = group(r for r, a, b in in_train if a != idx and b != idx)
        model = learn(training, graph)
        queries = [r for r in rows if fold(r.rewritten) == idx]
        if set(model.plain).intersection({q.rewritten for q in queries}):
            raise ValueError("原句泄露")
        transferred = nearest(model.rewritten, queries)
        top, positive = predict(model.rewritten, sorted({r.rewritten for r in queries}))
        top_results.extend(probe(graph, top, queries))
        positive_results.extend(probe(graph, positive, queries))
        strict += sum(r.distinct == 1 for r in probe(graph, model.rewritten, queries))
        values = probe(graph, transferred, queries)
        details.append(
            {
                "fold": idx,
                "labels": model.labeled,
                "training": len(training),
                "forms": len(model.rewritten),
                **summary(values),
            }
        )
        outcomes.extend(values)
    if len(outcomes) != len(rows):
        raise ValueError("折外结果不完整")
    return {
        "folds": details,
        "fallback": summary(outcomes),
        "strict_accepted": strict,
        "svm_top": summary(top_results),
        "svm_positive": summary(positive_results),
    }


def no_alignment(pool: Pool, graph: Graph, rows: list[Row]) -> Score:
    """不利用平行改写，直接在原题字面形式上做字符近邻迁移。"""
    original = learn(pool, graph).plain
    keys = {r.rewritten for r in rows}
    missing = [r for r in rows if r.rewritten not in original]
    rules = {k: Counter(v) for k, v in original.items() if k in keys}
    rules.update(nearest(original, missing))
    return {"unseen_rows": len(missing), **summary(probe(graph, rules, rows))}
