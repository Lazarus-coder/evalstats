"""Run in a checkout of https://github.com/ianarawjo/evalstats at bf7beee."""

import numpy as np

import evalstats as es

scores = {
    "A": np.array([[1, 1, 1], [0, 0, 0]] * 11),
    "B": np.array([[1, 1, 0], [1, 0, 0]] * 11),
}
result = es.compare(
    scores, factors="model", pairwise_test="wilcoxon", simultaneous_ci=False
)
pair = result.pairwise.get("A", "B")
print(pair.effect_size, pair.p_value, [row["band"] for row in result.rank_bands()])
