"""Use an evalstats checkout at bf7beee, then repeat with the rank fix applied.

python /path/to/replay_wino.py . simulations/out/inspect_benchmarks.csv

Input https://github.com/ianarawjo/evalstats/blob/bf7beee94ee4e518583625d7f618235a1838d01f/simulations/out/inspect_benchmarks.csv
Requires the project's runtime dependencies. No inference or network access.
"""

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import evalstats as es

assert Path(es.__file__).resolve().parent.parent == root
path = Path(sys.argv[2])
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "f412410b559109939f8722bf007b73f18e1e3d6668352a92ddb0b877a2e43fa2"
)
data = pd.read_csv(path, usecols=["benchmark", "model", "item_id", "run_idx", "score"])
data = data[data.benchmark == "winogrande"]
table = data.pivot(index="item_id", columns=["model", "run_idx"], values="score")
assert table.shape == (1000, 30) and set(table.values.ravel()) == {0, 1}
models = {
    "llama": "openrouter/meta-llama/llama-3.1-8b-instruct",
    "gemma": "openrouter/google/gemma-3n-e4b-it",
}
scores = {name: table[model].to_numpy() for name, model in models.items()}
assert all(v.shape == (1000, 5) for v in scores.values())

# Explicitly compare only these two models for the unadjusted Wilcoxon diagnostic.
default = es.compare(scores, factors="model").pairwise.get("llama", "gemma")
result = es.compare(
    scores, factors="model", pairwise_test="wilcoxon", simultaneous_ci=False
)
pair = result.pairwise.get("llama", "gemma")
print("Default test", default.p_test, default.p_value)
print("Pair effect, unadjusted Wilcoxon p", pair.effect_size, pair.p_value)
matches = []
for name, diffs in [
    ("Subtracted means", scores["llama"].mean(1) - scores["gemma"].mean(1)),
    ("Success counts", scores["llama"].sum(1) - scores["gemma"].sum(1)),
]:
    nz = diffs[diffs != 0]
    ranks = rankdata(abs(nz))
    effect = np.dot(np.sign(nz), ranks) / ranks.sum()
    p_value = wilcoxon(diffs).pvalue
    print(name, "effect, unadjusted Wilcoxon p", float(effect), float(p_value))
    if math.isclose(effect, pair.effect_size, abs_tol=1e-12):
        assert math.isclose(p_value, pair.p_value, abs_tol=1e-12)
        print("Matches engine")
        matches.append(name)

assert len(matches) == 1
