"""路径筛选和集合一致性判定。只接收当前图、主题实体和训练所得路径票数。"""

from collections.abc import Mapping
from dataclasses import dataclass

from .graph import EMPTY, Graph, Route


@dataclass(frozen=True, slots=True)
class Attempt:
    route: Route
    votes: int
    first: bool
    answers: frozenset[str]


@dataclass(frozen=True, slots=True)
class Decision:
    attempts: tuple[Attempt, ...]
    viable: tuple[Attempt, ...]
    distinct: int

    @property
    def status(self) -> str:
        if not self.attempts:
            return "unseen"
        if not self.viable:
            return "empty"
        return "agree" if self.distinct == 1 else "clarify"

    @property
    def answer(self) -> frozenset[str]:
        return self.viable[0].answers if self.status == "agree" else EMPTY


def decide(graph: Graph, topic: str, votes: Mapping[Route, int]) -> Decision:
    ordered = sorted(votes, key=lambda route: (-votes[route], route))
    attempts = []
    for path in ordered:
        possible = bool(graph.neighbors(topic, path[0], path[1]))
        answers = graph.execute(topic, path) if possible else EMPTY
        attempts.append(Attempt(path, votes[path], possible, answers))
    viable = tuple(attempt for attempt in attempts if attempt.answers)
    return Decision(tuple(attempts), viable, len({at.answers for at in viable}))
