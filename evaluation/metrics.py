"""集合指标。强制作答时，空预测也计入分母。"""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from hop.corpus import Row
from hop.decision import Decision
from hop.graph import EMPTY

Score = dict[str, int | float | None]


@dataclass(frozen=True, slots=True)
class Outcome:
    text: bool
    first: bool
    full: bool
    f1: float
    paths: int
    viable: int
    distinct: int
    votes: int
    total: int


def score(d: Decision, row: Row) -> Outcome:
    raw = d.attempts[0].answers if d.attempts else EMPTY
    first = next((a.answers for a in d.attempts if a.first), EMPTY)
    chosen = d.viable[0].answers if d.viable else EMPTY
    f1 = 2 * len(chosen & row.answers) / (len(chosen) + len(row.answers))
    votes = d.viable[0].votes if d.viable else 0
    return Outcome(
        raw == row.answers,
        first == row.answers,
        chosen == row.answers,
        f1,
        len(d.attempts),
        len(d.viable),
        d.distinct,
        votes,
        sum(a.votes for a in d.viable),
    )


def summary(rows: list[Outcome]) -> Score:
    n = len(rows)
    accepted = [r for r in rows if r.distinct == 1]
    good = sum(r.full for r in accepted)
    decisions = len(accepted)
    return {
        "n": n,
        "text": sum(x.text for x in rows),
        "first": sum(x.first for x in rows),
        "full": sum(x.full for x in rows),
        "mean_f1": sum(x.f1 for x in rows) / n if n else None,
        "multi": sum(r.paths > 1 for r in rows),
        "miss": sum(r.paths == 0 for r in rows),
        "empty": sum(r.viable == 0 and r.paths > 0 for r in rows),
        "one_path": sum(r.viable == 1 for r in rows),
        "one_path_wrong": sum(r.viable == 1 and not r.full for r in rows),
        "converge": sum(r.viable > 1 and r.distinct == 1 for r in rows),
        "conflict": sum(r.distinct > 1 for r in rows),
        "conflict_wrong": sum(r.distinct > 1 and not r.full for r in rows),
        "accepted": decisions,
        "wrong": decisions - good,
        "coverage": decisions / n if n else None,
        "risk": 1 - good / decisions if decisions else None,
    }


def frequency_at_coverage(rows: Iterable[Outcome], target: int) -> Score:
    """等覆盖率下按最高票占比排序。边界同分的题按等概率抽样的期望计错。"""
    bins: dict[Fraction, list[bool]] = {}
    for r in rows:
        if r.viable:
            bins.setdefault(Fraction(r.votes, r.total), []).append(r.full)
    left, errors = target, 0.0
    for threshold, values in sorted(bins.items(), reverse=True):
        take = min(len(values), left)
        errors += take * (len(values) - sum(values)) / len(values)
        left -= take
        if not left:
            return {
                "accepted": target,
                "expected_errors": errors,
                "cutoff": float(threshold),
                "tied": len(values),
                "taken": take,
            }
    raise ValueError("没有足够的非空候选")
