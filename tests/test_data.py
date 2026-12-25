import csv
import hashlib
import json
import unittest
from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

from evaluation.audit import labels, probe, training_truth
from evaluation.metrics import summary
from hop.corpus import Row, pairs
from hop.download import DATA, HOME, check
from hop.examples import questions
from hop.graph import Graph, Route, read_edges
from hop.learn import Model, Pool, group, learn, serialize
from hop.presentation import ask
from hop.selection import matches
from tests.sql_oracle import create_database, lookup


@unittest.skipUnless(
    (DATA / "3-hop/ntm/qa_train.txt").exists(), "需要先运行 hop.download"
)
class Reproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = Graph(read_edges(DATA / "kb.txt"))
        cls.pool = group(pairs(DATA, "train"))
        cls.model = learn(cls.pool, cls.graph)

    graph: Graph
    pool: Pool
    model: Model

    def test_manifest(self) -> None:
        for entry in json.loads((HOME / "metaqa.json").read_text(encoding="utf8")):
            payload = (DATA / entry["file"]).read_bytes()
            self.assertTrue(check(payload, entry["size"], entry["sha256"]))

    def test_omission_strata_cover_every_record(self) -> None:
        with (HOME / "results/missing.csv").open(encoding="utf8") as stream:
            runs = list(csv.DictReader(stream))
        self.assertEqual(len(runs), 30)
        for row in runs:
            for metric in ("n", "accepted", "wrong"):
                values = [
                    int(row[f"{metric}_{size}"])
                    for size in ("1", "2to5", "6to10", "11to20", "over20")
                ]
                self.assertEqual(sum(values), int(row[metric]))
            self.assertEqual(
                int(row["wrong"]), int(row["with_extras"]) + int(row["only_omissions"])
            )

    def test_selection_and_route_identity(self) -> None:
        self.assertEqual(self.model.labeled, 443)
        self.assertEqual(len(self.pool), 360)
        truth = training_truth(DATA, self.pool)
        self.assertEqual({k: (v,) for k, v in truth.items()}, self.model.paths)

    def test_recompute_all_predictions(self) -> None:
        expected = json.loads((HOME / "results/main.json").read_text(encoding="utf8"))
        digest = hashlib.sha256(serialize(self.model.rewritten).encode()).hexdigest()
        self.assertEqual(expected["training"]["model_sha256"], digest)
        rows = list(pairs(DATA, "test"))
        scores = probe(self.graph, self.model.rewritten, rows)
        self.assertEqual(summary(scores), expected["test"]["all"])
        self.assertEqual(len(rows), 29146)

    def test_reference_route_execution(self) -> None:
        for row, path in zip(pairs(DATA, "test"), labels(DATA, "test"), strict=True):
            self.assertEqual(self.graph.execute(row.topic, path), row.answers)

    def test_demo_is_live_inference(self) -> None:
        answers = [ask(self.graph, self.model.rewritten, q) for q in questions(DATA)]
        self.assertEqual(
            [x["status"] for x in answers],
            ["agree", "agree", "clarify", "agree", "agree"],
        )
        self.assertEqual(answers[3]["answer"], ["1956"])

    def test_hidden_labels_do_not_change_model(self) -> None:
        used: set[tuple[int, int]] = set()

        def record(
            graph: Graph, sample: Row, routes: tuple[Route, ...]
        ) -> tuple[Route, ...]:
            used.add((sample.hops, sample.line))
            return matches(graph, sample, routes)

        with patch("hop.selection.matches", record):
            learn(self.pool, self.graph)
        self.assertEqual(len(used), self.model.labeled)
        masked = group(
            row if (row.hops, row.line) in used else replace(row, answers=frozenset())
            for rows in self.pool.values()
            for row in rows
        )
        self.assertEqual(self.model, learn(masked, self.graph))

    def test_sql_matches_all_candidate_answer_sets(self) -> None:
        with closing(create_database(DATA / "kb.txt")) as db:
            for row in pairs(DATA, "test"):
                for route in self.model.rewritten[row.rewritten]:
                    expected = lookup(db, row.topic, route)
                    self.assertEqual(self.graph.execute(row.topic, route), expected)
                    self.assertEqual(
                        self.graph.witnesses(row.topic, route).keys(), expected
                    )
