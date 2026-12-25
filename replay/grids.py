"""Count-grid parity and non-binary controls through evalstats' public API."""

import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import evalstats as es


def ref(d):
    nonzero = d[d != 0]
    if not len(nonzero):
        return 0.0, 1.0
    ranks = rankdata(abs(nonzero))
    return float(np.dot(np.sign(nonzero), ranks) / ranks.sum()), float(
        wilcoxon(d).pvalue
    )


def check_pair(a, b, method, rank, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = es.compare(
            {"A": a, "B": b},
            factors="model",
            method=method,
            pairwise_test=rank,
            n_bootstrap=200,
            simultaneous_ci=False,
        )
    p = res.pairwise.get("A", "B")
    out = res.to_dict()["pairwise"][0]
    if rank == "wilcoxon":
        out.pop("p_value", None)
        out.pop("significant", None)
    print(json.dumps(out, sort_keys=True))
    exact, wp = expected
    if abs(p.rank_biserial - exact) > 1e-12 or (
        rank == "wilcoxon" and abs(p.p_value - wp) > 1e-12
    ):
        print("discrepancy", a.shape, method, rank, file=sys.stderr)
    assert p.rank_biserial == -res.pairwise.get("B", "A").rank_biserial


for r in (3, 4, 5, 6, 7, 8, 9, 10, 11):
    # Cover each pair of possible counts, with asymmetric extra ties and a zero.
    pairs = list(itertools.product(range(r + 1), repeat=2)) + [
        (r, r - 1),
        (1, 0),
        (0, 0),
    ]
    counts = np.array(pairs)
    a, b = (np.arange(r) < counts[..., None]).astype(int).transpose(1, 0, 2)
    for method in (
        "auto",
        "bootstrap",
        "mj_floor",
        "t_interval",
        "logit_t",
        "sign_test",
        "newcombe",
    ):
        for rank in ("wilcoxon", "auto"):
            check_pair(a, b, method, rank, ref(counts[:, 0] - counts[:, 1]))
# Equal-sized genuinely continuous differences must not be collapsed.
a, b = (
    np.array([[0.25 + 1e-13] * 3, [0.0] * 3] * 11),
    np.array([[0.0] * 3, [0.25] * 3] * 11),
)
for method in ("auto", "bootstrap", "t_interval"):
    check_pair(a, b, method, "wilcoxon", ref(a.mean(1) - b.mean(1)))
