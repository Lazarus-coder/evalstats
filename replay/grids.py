"""Offline numerical diagnostic only. Supply the pinned upstream evaluation CSV.
https://raw.githubusercontent.com/ianarawjo/evalstats/bf7beee94ee4e518583625d7f618235a1838d01f/simulations/out/inspect_benchmarks.csv
python grids.py /path/to/inspect_benchmarks.csv /path/to/evalstats
"""

import hashlib
import math
import sys
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd

root = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(root))
import evalstats as es

assert Path(es.__file__).resolve().parent == root / "evalstats"


def rank_effect(obs):
    counts = Counter(abs(float(x)) for x in obs if x)
    ranks = {}
    n = 0
    for value, count in sorted(counts.items()):
        ranks[value] = n + (count + 1) / 2
        n += count
    return sum(math.copysign(ranks[abs(x)], x) for x in obs if x) / (n * (n + 1) / 2)


def magnitude(x):
    return sum(abs(x) >= t for t in (0.1, 0.3, 0.5))


path = Path(sys.argv[1])
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "f412410b559109939f8722bf007b73f18e1e3d6668352a92ddb0b877a2e43fa2"
)
df = pd.read_csv(path, usecols=["benchmark", "model", "item_id", "run_idx", "score"])
for suite in ("arc", "piqa", "winogrande"):
    data = df[df.benchmark == suite].rename(
        columns={"item_id": "item", "run_idx": "run"}
    )[["model", "item", "run", "score"]]
    cells = data.pivot(index=["model", "item"], columns="run", values="score")
    assert (
        cells.shape == (6000, 5)
        and set(data.score) == {0, 1}
        and not cells.isna().any().any()
    )
    totals = cells.sum(axis=1).unstack("model")
    assert totals.shape == (1000, 6) and not totals.isna().any().any()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = es.compare(
            es.load_from(data), factors="model", design="paired", n_bootstrap=200
        )
    pairs = result.pairwise.results
    assert len(pairs) == 15
    changes = 0
    flips = 0
    changed = 0
    biggest = 0
    for (a, b), pair in pairs.items():
        r = rank_effect(totals[a] / 5 - totals[b] / 5)
        assert math.isclose(r, pair.effect_size, abs_tol=1e-12, rel_tol=0)
        exact = rank_effect(totals[a] - totals[b])
        if abs(r - exact) > 1e-12:
            changed += 1
        biggest = max(biggest, abs(exact - r))
        if r * exact < 0:
            flips += 1
        if magnitude(r) != magnitude(exact):
            changes += 1
            print(
                suite, a.split("/")[-1], b.split("/")[-1], round(r, 6), round(exact, 6)
            )
    print(suite, len(pairs), changed, changes, flips, round(biggest, 6))
