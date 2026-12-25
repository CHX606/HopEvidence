"""在线模型不读取这些统计。运行 python -m evaluation.run 复算论文表格。"""

import csv
import gzip
import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path

from hop.corpus import Row, pairs
from hop.download import DATA, HOME, LOCAL
from hop.graph import Graph, read_edges
from hop.learn import SEED, Model, Pool, group, learn, serialize

from .audit import labels, probe, report, training_truth
from .homonyms import inspect
from .metrics import Outcome
from .replicate import SEEDS, repeat
from .stress import holdout, no_alignment, omissions
from .uncertainty import paired_intervals

OUT = HOME / "results"


def write_json(name: str, obj: object) -> None:
    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def write_csv(path: Path, data: Iterable[Mapping[str, object]]) -> None:
    rows = list(data)
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator=os.linesep
        )
        writer.writeheader()
        writer.writerows(rows)


def log_rows(split: str, rows: list[Row], outcomes: list[Outcome]) -> None:
    """仅保存在本地。逐行记录标识和对错，不存储上游问答内容。"""
    with gzip.open(LOCAL / f"{split}.jsonl.gz", "wt", encoding="utf8") as stream:
        for row, result in zip(rows, outcomes, strict=True):
            record = {"hop": row.hops, "line": row.line, **asdict(result)}
            stream.write(json.dumps(record) + "\n")


def audit_split(
    graph: Graph, model: Model, pool: Pool, split: str, rows: list[Row]
) -> dict[str, object]:
    types = list(labels(DATA, split))
    result, outcomes = report(graph, model, rows, types)
    result["cluster_ci"] = paired_intervals(rows, outcomes, SEED)
    seen = {(r.topic, r.plain) for group_rows in pool.values() for r in group_rows}
    result["repeated_plain_item"] = sum((r.topic, r.plain) in seen for r in rows)
    result["repeated_rewrite_form"] = sum(r.rewritten in model.rewritten for r in rows)
    log_rows(split, rows, outcomes)
    return result


def write_baseline(
    graph: Graph, pool: Pool, model: Model, edge_count: int, test: list[Row]
) -> None:
    raw = serialize(model.rewritten)
    (LOCAL / "model.json").write_text(raw, encoding="utf8")
    catalog = {
        "edges": edge_count,
        "training_rows": sum(map(len, pool.values())),
        "patterns": len(pool),
        "labels": model.labeled,
        "seed": SEED,
        "ntm_rules": len(model.rewritten),
        "ambiguity": dict(Counter(map(len, model.rewritten.values()))),
        "model_sha256": hashlib.sha256(raw.encode()).hexdigest(),
    }
    dev = list(pairs(DATA, "dev"))
    write_json(
        "main.json",
        {
            "training": catalog,
            "dev": audit_split(graph, model, pool, "dev", dev),
            "test": audit_split(graph, model, pool, "test", test),
        },
    )
    print("主实验及按句式聚类的配对区间已生成", flush=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    edges = read_edges(DATA / "kb.txt")
    graph = Graph(edges)
    pool = group(pairs(DATA, "train"))
    model = learn(pool, graph)
    test = list(pairs(DATA, "test"))
    write_baseline(graph, pool, model, len(edges), test)
    write_json(
        "transfer.json",
        {
            "without_pairs": no_alignment(pool, graph, test),
            "unseen": holdout(pool, graph, test),
        },
    )
    print("未见句式与无配对实验已生成", flush=True)
    truth = training_truth(DATA, pool)
    write_csv(OUT / "selection.csv", repeat(graph, pool, test, truth))
    print("四种选样方法的十次重复实验已生成", flush=True)
    prior = probe(graph, model.rewritten, test)
    damage_rows = (
        x for s in SEEDS for x in omissions(edges, model.rewritten, test, prior, s)
    )
    write_csv(OUT / "missing.csv", damage_rows)
    print("图谱缺边实验已生成", flush=True)
    write_json(
        "homonyms.json", {s: inspect(graph, DATA, s) for s in ("train", "dev", "test")}
    )
    print("同名对照已生成", flush=True)


if __name__ == "__main__":
    main()
