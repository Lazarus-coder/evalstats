"""Aggregate diagnostic only. Usage: python audit.py CHECKOUT CSV."""

import hashlib
import json
import math
import sys
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import evalstats as es

assert Path(es.__file__).resolve().parent.parent == Path(sys.argv[1]).resolve()
path = Path(sys.argv[2])
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "f412410b559109939f8722bf007b73f18e1e3d6668352a92ddb0b877a2e43fa2"
)
df = pd.read_csv(path, usecols=["benchmark", "model", "item_id", "run_idx", "score"])


def direct_rank(d):
    counts = Counter(abs(float(x)) for x in d if x)
    idx = 0
    mid = {}
    for k, n in sorted(counts.items()):
        mid[k] = idx + (n + 1) / 2
        idx += n
    return sum(math.copysign(mid[abs(x)], x) for x in d if x) / (idx * (idx + 1) / 2)


for suite in ("arc", "piqa", "winogrande", "gsm8k", "hellaswag", "boolq"):
    d = df.loc[df.benchmark == suite].rename(
        columns={"item_id": "item", "run_idx": "run"}
    )[["model", "item", "run", "score"]]
    assert set(d.score) == {0, 1} and d.run.nunique() == 5
    cells = d.pivot(index="item", columns=["model", "run"], values="score").dropna()
    assert cells.shape[1] == 5 * d.model.nunique()
    if cells.empty:
        print(suite, "no complete common items")
        continue
    data = d.loc[d.item.isin(cells.index)]
    totals = data.groupby(["item", "model"]).score.sum().unstack("model")
    assert len(totals) == len(cells) and not totals.isna().any().any()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        normal = es.compare(
            es.load_from(data), factors="model", design="paired", n_bootstrap=200
        )
        kwargs = {
            "factors": "model",
            "design": "paired",
            "pairwise_test": "wilcoxon",
            "simultaneous_ci": False,
            "n_bootstrap": 200,
        }
        rank = es.compare(es.load_from(data), correction="none", **kwargs)
        adjusted = es.compare(es.load_from(data), **kwargs)
    pairs = normal.pairwise.results
    assert len(pairs) == 15
    effects = p_values = flips = classes = cross = 0
    default = json.dumps(normal.to_dict(), allow_nan=False, sort_keys=True)
    for (a, b), pair in pairs.items():
        counts = totals[a] - totals[b]
        exact = direct_rank(counts)
        wr = rank.pairwise.get(a, b)
        exactp = wilcoxon(counts).pvalue if counts.any() else 1.0
        effects += int(abs(exact - pair.effect_size) > 1e-12)
        p_values += int(
            not math.isclose(wr.p_value, exactp, rel_tol=1e-10, abs_tol=1e-14)
        )
        flips += int(exact * pair.effect_size < 0)
        classes += int(
            any(
                (abs(exact) >= t) != (abs(pair.effect_size) >= t)
                for t in (0.1, 0.3, 0.5)
            )
        )
        cross += int((wr.p_value < 0.05) != (exactp < 0.05))
        if exact * pair.effect_size < 0 or (wr.p_value < 0.05) != (exactp < 0.05):
            print(
                a.split("/")[-1],
                b.split("/")[-1],
                pair.effect_size,
                exact,
                wr.p_value,
                exactp,
            )
    print(suite, len(totals), len(pairs), effects, p_values, flips, classes, cross)
    print(
        "check",
        suite,
        hashlib.sha256(default.encode()).hexdigest(),
        adjusted.pairwise.correction_method,
        [p["significant"] for p in adjusted.to_dict()["pairwise"]],
        [b["band"] for b in adjusted.rank_bands()],
    )
