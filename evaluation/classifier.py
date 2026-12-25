"""在句式隔离实验中比较字符近邻和多标签线性分类器。"""

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]
from sklearn.multiclass import OneVsRestClassifier  # type: ignore[import-untyped]
from sklearn.svm import LinearSVC  # type: ignore[import-untyped]

from hop.learn import SEED, Rules


def predict(rules: Rules, queries: list[str]) -> tuple[Rules, Rules]:
    """训练句式各一行，标签为其学得的候选路径集合。推理时不读参考路径。"""
    keys = sorted(rules)
    routes = sorted({route for rule in rules.values() for route in rule})
    if set(keys) & set(queries):
        raise ValueError("折外分类器读取了被留出的句式")
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    x = vectorizer.fit_transform(keys)
    y = np.array([[int(p in rules[k]) for p in routes] for k in keys])
    svm = LinearSVC(
        C=1, class_weight="balanced", dual=True, random_state=SEED, max_iter=10000
    )
    model = OneVsRestClassifier(svm).fit(x, y)
    margins = model.decision_function(vectorizer.transform(queries))
    top: Rules = {}
    all_positive: Rules = {}
    for key, values in zip(queries, margins, strict=True):
        order = np.argsort(-values, kind="stable")
        top[key] = Counter({routes[order[0]]: 1})
        # 接口按整数降序，使用名次只保持排序，作答条件不依赖分值大小。
        all_positive[key] = Counter(
            {routes[i]: len(routes) - j for j, i in enumerate(order) if values[i] > 0}
        )
    return top, all_positive
