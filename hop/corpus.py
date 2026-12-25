"""输入解析。原题与改写只按作者定义的行号配对。"""

import html
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ENTITY = re.compile(r"([^\[\]]*)\[([^\[\]]+)\]([^\[\]]*)")


def split_question(text: str) -> tuple[str, str]:
    match = ENTITY.fullmatch(text)
    if not match:
        raise ValueError("请用一对英文方括号标明题中的电影名或人名。")
    left, name, right = match.groups()
    words = re.findall(r"[^\W_]+", html.unescape(left + " entity " + right).casefold())
    return " ".join(words), name


@dataclass(frozen=True, slots=True)
class Row:
    topic: str
    plain: str
    rewritten: str
    answers: frozenset[str]
    question: str
    original: str
    hops: int
    line: int


def pairs(folder: Path, split: str) -> Iterator[Row]:
    for hops in (2, 3):
        base = folder / f"{hops}-hop"
        name = f"qa_{split}.txt"
        with (
            (base / "vanilla" / name).open(encoding="utf8") as raw,
            (base / "ntm" / name).open(encoding="utf8") as ntm,
        ):
            for i, (one, two) in enumerate(zip(raw, ntm, strict=True), 1):
                yield parse_pair(one, two, hops, i)


def parse_pair(one: str, two: str, hops: int, i: int) -> Row:
    original, answer = one.rstrip("\r\n").split("\t")
    question, paired = two.rstrip("\r\n").split("\t")
    key, topic = split_question(original)
    paraphrase, other = split_question(question)
    gold = frozenset(answer.split("|"))
    if topic != other or not all(gold) or gold != frozenset(paired.split("|")):
        raise ValueError(f"不匹配的配对记录 {hops}-hop/{i}")
    return Row(topic, key, paraphrase, gold, question, original, hops, i)
