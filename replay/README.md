# Signed ranks on equal binary runs

Tested against [evalstats bf7beee](https://github.com/ianarawjo/evalstats/tree/bf7beee94ee4e518583625d7f618235a1838d01f). This issue concerns the original signed-rank computation and is independent of the JSON API in [#20](https://github.com/ianarawjo/evalstats/issues/20).

## Public API reproduction

```python
import evalstats as es
import numpy as np

scores = {"A": np.array([[1, 1, 1], [0, 0, 0]] * 11),
          "B": np.array([[1, 1, 0], [1, 0, 0]] * 11)}
result = es.compare(scores, factors="model", pairwise_test="wilcoxon", simultaneous_ci=False)
pair = result.pairwise.get("A", "B")
print(pair.effect_size, pair.p_value, [row["band"] for row in result.rank_bands()])
```

A and B each have 33 successes in 66 trials and each wins 11 of 22 paired items by exactly one success. All nonzero absolute count differences are 1, so all ranks should be 11.5. Their positive and negative rank sums are equal.

| Source | Rank-biserial correlation | Wilcoxon p | Rank bands |
|---|---:|---:|---|
| Existing engine | 0.4782608695652174 | 0.04300044544620295 | [1, 2] |
| Count reference and patched engine | 0 | 1 | [1, 1] |

The engine computes positive differences as `1 - 2/3` and negative differences as `0 - 1/3`. Their absolute values differ by one floating-point unit, so all 11 positive ranks end up above all 11 negative ranks. The default binary test uses CI inversion and already returns p=1 in this example. The band change requires requesting Wilcoxon and disabling simultaneous CIs.

## Recorded model scores

The public [Inspect CSV](https://github.com/ianarawjo/evalstats/blob/bf7beee94ee4e518583625d7f618235a1838d01f/simulations/out/inspect_benchmarks.csv) is pinned by SHA-256 in the scripts. `replay_wino.py` checks all 1,000 WinoGrande items and the two selected models' five runs per item. For Llama 3.1 8B minus Gemma 3n the values are as follows.

| Source | Rank-biserial correlation | Unadjusted Wilcoxon p |
|---|---:|---:|
| Existing engine | −0.072325276 | 0.125536744 |
| Count reference and patched engine | −0.100550190 | 0.032926861 |

The two-model default binary p-value is 0.022532463 in both revisions. The Wilcoxon comparison is a diagnostic selected after looking at multiple pairs. It does not establish a new six-model ranking or a multiplicity-adjusted discovery.

`audit.py` uses the intersection of complete items across all six models within each task. All 75 pairwise effects matched the count reference after the fix. There were no sign reversals. Three effects crossed magnitude boundaries. The WinoGrande pair above was the only unadjusted Wilcoxon p-value crossing 0.05. Across these five tables the default `to_dict()` output matched the baseline after sorting keys, and the six-model Shaffer-adjusted Wilcoxon decisions and rank bands were unchanged. That revision does not include the effect in its dictionary. BoolQ had no common complete items and was excluded.

| Task | Complete items | Pairs | Effect mismatches before | Magnitude changes |
|---|---:|---:|---:|---:|
| ARC | 1,000 | 15 | 15 | 0 |
| PIQA | 1,000 | 15 | 15 | 1 |
| WinoGrande | 1,000 | 15 | 15 | 2 |
| GSM8K | 248 | 15 | 15 | 0 |
| HellaSwag | 465 | 15 | 15 | 0 |

## Scope and validation

The implementation uses integer success-count differences for ranking only if the complete paired input matrices have the same shape, at least three runs, and every score is exactly 0 or 1. It does not infer denominators from averaged inputs or round continuous scores. It keeps `per_input_diffs` and all nonrank calculations unchanged. Changing that public array also changed the existing nonrank GSM8K report in a trial implementation. Reversed pairs negate the count differences. Attached PPI effects keep precedence. Independent LMM contrast construction and direct calls to the generic `es.tests.wilcoxon` on pre-averaged data are outside scope. The extra private count vector costs one integer per item per eligible pair.

Start in a clone of this fork on `reproduce/signed-ranks` with the project dependencies and pytest installed. All inputs come from the original tree. No online model access or additional datasets are needed.

```sh
scripts="$PWD/replay"
git worktree add --detach ../before bf7beee94ee4e518583625d7f618235a1838d01f
git worktree add --detach ../after 5ee8515716769b46277a1a597987dd5051d1941c
for version in before after
do
  (
    cd "../$version" || exit 1
    PYTHONPATH=. python "$scripts/repro.py"
    python "$scripts/replay_wino.py" . simulations/out/inspect_benchmarks.csv
    python "$scripts/audit.py" . simulations/out/inspect_benchmarks.csv
    python "$scripts/grids.py" . > "../$version.jsonl" 2> "../$version.err"
  )
done
diff -u ../before.jsonl ../after.jsonl
wc -l ../before.err ../after.err
(cd ../after && python -m pytest -q tests/test_compare.py -k 'preserve_signed_rank or binary_signed_rank or distinct_signed_rank')
(cd ../after && PYTHONPATH=. python "$scripts/simulation.py")
```

`audit.py` prints item and pair counts, effect mismatches, p-value mismatches, sign reversals, magnitude changes and crossings of the 0.05 threshold. Its second line per task records the default output digest and adjusted decisions for comparison between revisions. Checks use 200 bootstrap samples. A p-value mismatch here means disagreement with the count reference beyond a relative tolerance of 1e−10 and absolute tolerance of 1e−14.

`grids.py` checks all count combinations for 3–11 runs with seven interval methods and adds three continuous controls. The baseline reports 91 discrepancies against the independent reference. The revised implementation reports zero and the 129 lines of other output match exactly. The file comparisons use the pinned revisions above, which predate the structured effect-size API.

The simulation change makes the repository's two-arm harness use the same exact rank inputs. With Python 3.12.16, numpy 2.5.5, scipy 1.18.1 and pandas 3.1.2, `simulation.py` compared 2,000 draws per cell using the harness's binary generator at 80 items, baseline probabilities 0.2, 0.5 and 0.8, ICC 0.5, effects 0 and 0.10, and 3, 4 and 5 runs. At alpha 0.05, pooled null rejection rates across these scenarios were 4.956% before and 4.944% after. Positive-effect rejection rates were 79.611% before and 81.017% after, with some cells decreasing. All four-run controls matched exactly. This is a targeted numerical check with a fixed seed, not a general calibration or power guarantee. The complete cell results are in [simulation.txt](simulation.txt).


Prepared with Codex.
