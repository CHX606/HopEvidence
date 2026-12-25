import json
import random
import unittest
from collections import Counter
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.metrics import frequency_at_coverage, score
from hop.corpus import Row, parse_pair, split_question
from hop.decision import decide
from hop.graph import ROUTES, Graph, Route
from hop.learn import group, learn, load, serialize
from hop.presentation import ask
from hop.selection import rank_outputs, select

WR = ("writer", "movie", "year")
DR = ("director", "movie", "year")
ACT = ("actor", "movie", "actor")
EDGES = [
    ("A", "writer", "Kim"),
    ("A", "director", "Kim"),
    ("A", "year", "2000"),
    ("B", "director", "Kim"),
    ("B", "year", "2001"),
    ("A", "actor", "N"),
    ("A", "actor", "Q"),
    ("B", "actor", "R"),
    ("B", "actor", "N"),
    ("C", "director", "Lee"),
    ("C", "writer", "Lee"),
    ("C", "year", "2002"),
    ("D", "director", "D"),
    ("D", "year", "1999"),
    ("D", "actor", "Lee"),
    ("D", "actor", "P"),
]
G = Graph(EDGES)
VOTES: Counter[Route] = Counter({WR: 5, DR: 2})
RULES = {"when entity films": VOTES}


def example(who: str, answer: str) -> Row:
    return parse_pair(
        f"when did [{who}] write\t{answer}", f"when [{who}] films\t{answer}", 2, 1
    )


class Corpus(unittest.TestCase):
    def test_mask_at_start_middle_and_case(self) -> None:
        self.assertEqual(split_question("[T] &apos;s  YEAR?!"), ("entity s year", "T"))
        self.assertEqual(
            split_question("Who [é X] wrote?"), ("who entity wrote", "é X")
        )

    def test_require_topic(self) -> None:
        for bad in ("no name", "[A][B]", "[[name]]", "year []", "film [test"):
            with self.assertRaises(ValueError):
                split_question(bad)

    def test_align_answer_sets_and_topics(self) -> None:
        row = parse_pair("[J]\tA|B", "query [J]\tB|A|A", 3, 1)
        self.assertEqual(row.answers, {"A", "B"})
        with self.assertRaises(ValueError):
            parse_pair("[K]\tA", "[J]\tA", 2, 1)
        with self.assertRaises(ValueError):
            parse_pair("[J]\tA", "[J]\tB", 2, 1)

    def test_model_roundtrip(self) -> None:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.json"
            path.write_text(serialize(RULES), encoding="utf8")
            self.assertEqual(load(path), RULES)


class Execution(unittest.TestCase):
    def test_grammar(self) -> None:
        self.assertEqual(len(set(ROUTES)), 39)
        self.assertIn(WR, ROUTES)
        self.assertEqual(sum(len(p) == 3 for p in ROUTES), 21)

    def test_no_self_on_second_step(self) -> None:
        self.assertEqual(G.execute("N", ACT), {"Q", "R"})
        self.assertFalse(G.execute("Lee", ("writer", "movie", "director")))

    def test_film_can_share_the_person_name(self) -> None:
        self.assertEqual(G.execute("D", DR), {"1999"})
        self.assertEqual(G.witnesses("D", DR)["1999"], ("D", "D", "1999"))

    def test_three_steps_and_topic_exclusion(self) -> None:
        self.assertEqual(G.execute("A", ("movie", "actor", "movie", "year")), {"2001"})

    def test_path_correctness(self) -> None:
        for s in ("Kim", "Lee", "A", "B", "N", "D", "none"):
            for route in ROUTES:
                traces = G.witnesses(s, route)
                self.assertEqual(traces.keys(), G.execute(s, route))
                for end, path in traces.items():
                    self.assertEqual(path[0], s)
                    self.assertEqual(path[-1], end)
                    for (a, b), (u, v) in zip(
                        pairwise(route), pairwise(path), strict=True
                    ):
                        self.assertIn(v, G.neighbors(u, a, b))

    def test_duplicate_and_order_invariance(self) -> None:
        shuffled = EDGES * 2
        random.Random(8).shuffle(shuffled)
        self.assertEqual(G.index, Graph(shuffled).index)


class Answers(unittest.TestCase):
    def test_agreement_despite_two_paths(self) -> None:
        decision = decide(G, "Lee", VOTES)
        self.assertEqual(decision.answer, {"2002"})
        self.assertEqual(len(decision.viable), 2)

    def test_partial_overlap_is_not_agreement(self) -> None:
        decision = decide(G, "Kim", VOTES)
        self.assertEqual(decision.status, "clarify")
        self.assertFalse(decision.answer)
        self.assertEqual(len(decision.viable), 2)

    def test_unavailable_or_out_of_scope(self) -> None:
        self.assertEqual(ask(G, RULES, "when [Z] films")["status"], "empty")
        self.assertEqual(ask(G, RULES, "unknown [Kim]")["status"], "unseen")
        with self.assertRaises(ValueError):
            ask(G, RULES, "x" * 401)

    def test_ignore_infeasible_popular_path(self) -> None:
        self.assertEqual(decide(G, "D", VOTES).answer, {"1999"})

    def test_misleading_agreement_when_edge_removed(self) -> None:
        damaged = Graph([e for e in EDGES if e != ("B", "year", "2001")])
        self.assertEqual(decide(damaged, "Kim", VOTES).status, "agree")
        self.assertNotEqual(decide(damaged, "Kim", VOTES).answer, G.execute("Kim", DR))

    def test_do_not_return_hidden_gold(self) -> None:
        response = json.dumps(ask(G, RULES, "when [Kim] films"))
        self.assertNotIn("gold", response)
        self.assertNotIn("qtype", response)

    def test_paired_frequency_ties(self) -> None:
        d = decide(G, "Kim", VOTES)
        rows = [score(d, example("Kim", year)) for year in ("2000", "2001")]
        self.assertEqual(frequency_at_coverage(rows, 1)["expected_errors"], 0.5)


class Training(unittest.TestCase):
    def test_score_only_uses_predicted_sets(self) -> None:
        self.assertEqual(rank_outputs(G, "Lee", (WR, DR)), 0)
        self.assertEqual(rank_outputs(G, "Kim", (WR, DR)), 2)

    def test_one_or_two(self) -> None:
        rows = [example("Kim", "2000"), example("Lee", "2002")]
        routes, cost = select(G, rows, "active", 17)
        self.assertIn(WR, routes)
        self.assertLessEqual(cost, 2)
        self.assertEqual(select(G, rows, "random", 17)[1], cost)

    def test_no_route_from_irreconcilable_label(self) -> None:
        self.assertFalse(select(G, [example("Lee", "X")], "one", 12)[0])

    def test_consistent_models(self) -> None:
        training = group([example("Kim", "2000"), example("Lee", "2002")])
        self.assertEqual(learn(training, G), learn(training, G))
