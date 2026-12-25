import json
import unittest
from collections import Counter
from importlib.util import find_spec

from hop.download import HOME
from hop.graph import Route
from hop.learn import Rules


class TransferStudy(unittest.TestCase):
    def test_merged_folds(self) -> None:
        report = json.loads((HOME / "results/transfer.json").read_text(encoding="utf8"))
        held_out = report["unseen"]
        self.assertEqual(held_out["strict_accepted"], 0)
        self.assertEqual(sum(r["n"] for r in held_out["folds"]), 29146)
        for name in ["fallback", "svm_top", "svm_positive"]:
            outcome = held_out[name]
            total = sum(
                outcome[key] for key in ("accepted", "conflict", "empty", "miss")
            )
            self.assertEqual(total, 29146)
            self.assertLessEqual(outcome["wrong"], outcome["accepted"])

    @unittest.skipUnless(find_spec("sklearn"), "需要安装复算依赖")
    def test_classifier_rejects_overlap_and_returns_known_routes(self) -> None:
        from evaluation.classifier import predict

        routes: list[Route] = [
            ("actor", "movie", val) for val in ("year", "genre", "director")
        ]
        rules: Rules = {
            f"{word} entity {v}": Counter({p: 1})
            for word, p in zip(("years", "genres", "directors"), routes, strict=True)
            for v in ("films", "movies", "cinema")
        }
        with self.assertRaises(ValueError):
            predict(rules, ["years entity films"])
        single, multi = predict(rules, ["years entity movie", "directors entity movie"])
        for key in single:
            self.assertEqual(len(single[key]), 1)
            self.assertTrue(set(single[key]) <= set(routes))
            self.assertTrue(set(multi[key]) <= set(routes))
