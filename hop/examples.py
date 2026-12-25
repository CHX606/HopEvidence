"""在本地从公开测试集中抽取示范问句，不读取答案列或推理标签。"""

import json
from pathlib import Path

from .download import DATA, LOCAL

ITEMS = ((2, 993), (2, 6956), (2, 7075), (3, 558), (2, 3604))


def questions(data: Path) -> list[str]:
    result = {}
    for hops in (2, 3):
        filename = data / f"{hops}-hop" / "ntm" / "qa_test.txt"
        with filename.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream, 1):
                if (hops, i) in ITEMS:
                    result[hops, i] = line.split("\t", 1)[0]
    return [result[item] for item in ITEMS]


def main() -> None:
    data = questions(DATA)
    LOCAL.mkdir(exist_ok=True)
    (LOCAL / "examples.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf8"
    )
    print(f"已准备 {len(data)} 条演示问题。")


if __name__ == "__main__":
    main()
