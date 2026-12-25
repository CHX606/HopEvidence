"""对外只返回当前问题的推理证据，不返回测试标签。"""

from .corpus import split_question
from .decision import Attempt, decide
from .graph import Graph
from .learn import Rules

NAMES = {
    "actor": "演员",
    "writer": "编剧",
    "director": "导演",
    "movie": "电影",
    "genre": "类型",
    "year": "上映年份",
    "language": "语言",
}


def explain(graph: Graph, topic: str, attempt: Attempt) -> dict[str, object]:
    witnesses = graph.witnesses(topic, attempt.route)
    if set(witnesses) != attempt.answers:
        raise RuntimeError("路径重建与集合执行结果不一致")
    return {
        "roles": [NAMES[step] for step in attempt.route],
        "votes": attempt.votes,
        "answers": sorted(attempt.answers),
        "traces": witnesses,
    }


def ask(graph: Graph, rules: Rules, question: str) -> dict[str, object]:
    if len(question) > 400:
        raise ValueError("问题请控制在 400 个字符以内。")
    key, topic = split_question(question.strip())
    d = decide(graph, topic, rules.get(key, {}))
    return {
        "topic": topic,
        "status": d.status,
        "distinct": d.distinct,
        "answer": sorted(d.answer),
        "paths": [explain(graph, topic, a) for a in d.attempts],
    }
