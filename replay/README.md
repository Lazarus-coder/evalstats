# Checking the paired result API in evalstats

[Issue 20](https://github.com/ianarawjo/evalstats/issues/20) requests access to the existing effect size and input-count guidance. Both revisions use the same estimator. The frontend receives the signed effect for the orientation stored in each pair. Terminal rows sometimes reverse the pair to put the higher-ranked entity first.

## Offline comparison

Start in a clone of this fork with the normal runtime and test dependencies installed. The scripts check [the upstream base](https://github.com/ianarawjo/evalstats/tree/bf7beee94ee4e518583625d7f618235a1838d01f) and [the proposed change](https://github.com/Lazarus-coder/evalstats/tree/7bc6c0f9294cccd22d75307ab1ea39f872383197) in separate directories. The next commands use the branch containing this README.

```sh
git switch reproduce/arc-report
git worktree add --detach ../before bf7beee94ee4e518583625d7f618235a1838d01f
git worktree add --detach ../after 7bc6c0f9294cccd22d75307ab1ea39f872383197
python replay/replay_arc.py ../before --baseline
python replay/replay_arc.py ../after
(cd ../after && python -m pytest -q tests/test_frontend_api.py tests/test_summary_api_agreement.py tests/test_summary_shape_line.py tests/test_set_alpha_ci.py tests/test_compare.py tests/test_compare_conformance.py)
```

Tested with CPython 3.12.16, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2, plotext 6.1.0, scikit-posthocs 0.20.0 and pytest 9.2.0. No network access or model calls are needed during replay or tests.

The repository's [ARC example](https://github.com/ianarawjo/evalstats/blob/bf7beee94ee4e518583625d7f618235a1838d01f/examples/compare_arc_reliability_demo.py) has 500 stored scores for 50 questions, 2 models and 5 runs. The replay checks the SHA-256 digest and validates all cells before computing midranks independently. Both revisions gave the following results with identical summary text.

| Requested gap | Rough total input count from summary | Structured output after patch |
|---|---:|---:|
| Default | 200 | 200 |
| 0.10 | 262 | 262 |
| 1.00 | None | None |

The estimates are indicative totals, including the 50 items already tested. They do not establish statistical power. For Llama 3.1 8B minus Gemma 3n, the mean difference is −0.004 and the existing effect size is −0.057142857.

## Separate numerical diagnostic

The existing engine ranks the absolute differences of floating-point means. In the ARC example, ten deltas are −0.19999999999999996 and one is +0.2. Their absolute values correspond to the same one-run difference on a five-run binary grid. Ranking integer differences instead keeps those observations tied and gives −0.104761905. The patch reports the existing value unchanged.

To check this separately on the full repeated-score tables, use the [upstream Inspect CSV](https://github.com/ianarawjo/evalstats/blob/bf7beee94ee4e518583625d7f618235a1838d01f/simulations/out/inspect_benchmarks.csv) already present in the complete checkout. The diagnostic reads only numeric scores and identifiers, validates the digest, and uses the three complete six-model binary designs listed below.

```sh
python replay/grids.py ../before/simulations/out/inspect_benchmarks.csv ../before
```

Each selected benchmark has 1,000 complete items, 6 models and 5 runs. For all 45 pairs, independent midranks reproduce the existing engine on the floating-point inputs. Comparing those results with exact integer run-count differences gives the following diagnostic.

| Task | Pairs differing by more than 1e−12 | Magnitude category changes | Sign changes | Largest absolute difference |
|---|---:|---:|---:|---:|
| ARC | 15 of 15 | 0 | 0 | 0.033847 |
| PIQA | 15 of 15 | 1 | 0 | 0.028399 |
| WinoGrande | 15 of 15 | 2 | 0 | 0.028788 |

These counts apply to those selected comparisons only. They do not imply that leaderboard rankings, significance decisions or other scoring metrics changed.

Prepared with Codex.
