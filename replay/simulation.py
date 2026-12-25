"""Run with PYTHONPATH set to the patched evalstats checkout."""

import numpy as np
from scipy import stats

from evalstats.core.paired import _binary_run_counts
from simulations.harness.cases.pvalues import WILCOXON, _pairwise_pvalue
from simulations.harness.scenarios.synthetic import BINARY_SHAPES, sample_group_truth

rng = np.random.default_rng(9401)
reps, n = 2000, 80
print("base R gap old_p05 new_p05 switches")
for prop in (0.20, 0.50, 0.80):
    shape = next(s for s in BINARY_SHAPES if s.params == prop)
    for runs in (3, 4, 5):
        for effect in (0.0, 0.10):
            a, b = sample_group_truth(
                shape, reps * n, runs, 2, 0.5, rng, effects=np.array([0.0, effect])
            )
            old = (a.mean(axis=1) - b.mean(axis=1)).reshape(reps, n)
            new = _binary_run_counts(a, b).reshape(reps, n)
            assert np.array_equal(new, (a - b).sum(axis=1).reshape(reps, n))
            old_p = stats.wilcoxon(old, axis=1).pvalue
            new_p = stats.wilcoxon(new, axis=1).pvalue
            if runs == 4:
                np.testing.assert_array_equal(old_p, new_p)
            for i in range(10):
                s = slice(i * n, (i + 1) * n)
                p = _pairwise_pvalue(a[s], b[s], WILCOXON.name, 0, rng, "mean")
                assert abs(p - new_p[i]) < 1e-12
            print(
                prop,
                runs,
                effect,
                np.mean(old_p < 0.05),
                np.mean(new_p < 0.05),
                np.sum((old_p < 0.05) != (new_p < 0.05)),
            )
