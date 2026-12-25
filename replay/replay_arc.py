"""Check evalstats' public ARC example without model calls or network access.

Use a checkout of https://github.com/ianarawjo/evalstats at
bf7beee94ee4e518583625d7f618235a1838d01f with its runtime dependencies installed.
Run `python /path/to/replay_arc.py . --baseline`, then apply the #20 patch
and repeat without --baseline. The script reads only examples/arc_results.csv.
Tested with Python 3.12.16, numpy 2.5.5, pandas 3.1.2 and scipy 1.18.1.
"""

import argparse
import contextlib
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd


def signed_rank(deltas):
    """Compute midranks by counting smaller observations and ties directly."""
    d = [x for x in deltas if x]
    ranks = [
        1 + sum(abs(y) < abs(x) for y in d) + (sum(abs(y) == abs(x) for y in d) - 1) / 2
        for x in d
    ]
    return sum(math.copysign(rank, x) for rank, x in zip(ranks, d)) / sum(ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, nargs="?", default=Path.cwd())
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    root = args.checkout.resolve()
    sys.path.insert(0, str(root))
    import evalstats as es

    assert Path(es.__file__).resolve().parent == root / "evalstats"

    path = root / "examples" / "arc_results.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "6661d4fc84a504ad60cd70484c9b416e9267227820e28be70c3606f12e9b510c"
    df = pd.read_csv(path)
    assert set(df.score) == {0, 1}
    cells = df.pivot(index=["item", "model"], columns="run", values="score")
    assert cells.shape == (100, 5) and not cells.isna().any().any()
    totals = cells.sum(axis=1).unstack("model")
    assert totals.shape == (50, 2) and not totals.isna().any().any()
    print(
        f"{len(df)} scores, {len(totals)} items, {len(totals.columns)} models, {cells.shape[1]} runs"
    )
    for target in (None, 0.1, 1.0):
        result = es.compare(
            es.load_from(df),
            design="paired",
            factors="model",
            min_meaningful_diff=target,
        )
        data = result.to_dict()
        json.dumps(data, allow_nan=False)
        (pair,) = data["pairwise"]
        a, b = pair["a"], pair["b"]
        raw_deltas = totals[a] / cells.shape[1] - totals[b] / cells.shape[1]
        raw_effect = signed_rank(raw_deltas)
        assert math.isclose(pair["diff"], raw_deltas.mean(), abs_tol=1e-12)
        assert math.isclose(raw_effect, result.pairwise.results[a, b].effect_size)
        if target is None:
            # Ranking the integer differences instead preserves mathematical
            # ties. This is a diagnostic, separate from checking API parity.
            count_effect = signed_rank(totals[a] - totals[b])
            print(
                f"{a} minus {b}: diff={pair['diff']:.6f}; "
                f"reported rank-biserial={raw_effect:.9f}; "
                f"integer-grid diagnostic={count_effect:.9f}"
            )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result.summary()
        text = out.getvalue()
        match = re.search(r"(?:Rough guide: ~|[Tt]ry roughly )([\d,]+) inputs", text)
        printed = int(match[1].replace(",", "")) if match else None
        n = len(totals)
        half = (pair["ci_high"] - pair["ci_low"]) / 2
        assert abs(pair["diff"]) < half * 0.5
        needed = 4 * n if target is None else math.ceil(n * (half / (target / 2)) ** 2)
        assert printed == (needed if needed > n else None)
        frames = result.to_frame()["pairwise"]
        if args.baseline:
            assert "sample_size" not in data and "effect_size" not in pair
            assert "effect_size" not in frames.columns
        else:
            assert data["sample_size"] == (
                None
                if printed is None
                else {
                    "n_items": n,
                    "target_gap": target,
                    "n_needed": printed,
                    "applies_to": "all",
                    "basis": "ci_width" if target is None else "min_meaningful_diff",
                }
            )
            assert (
                pair["effect_size"]["value"] == frames.iloc[0].effect_size == raw_effect
            )
            assert (
                pair["effect_size"]["magnitude"] == frames.iloc[0].effect_size_magnitude
            )
            assert (
                result.methods()["effect_size"]["code"]
                == pair["effect_size"]["measure"]
            )
        print(
            f"target={target} printed_total={printed} "
            f"summary_sha256={hashlib.sha256(text.encode()).hexdigest()}"
        )
    print("Baseline checked" if args.baseline else "Structured output verified")


if __name__ == "__main__":
    main()
