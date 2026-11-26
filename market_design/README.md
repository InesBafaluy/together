# Market design studies

Run a numbered module from the repository root. Every study accepts
`--students`, `--trials` and `--seed`. Studies 01 and 08 accept a list of
student counts. The default settings vary with the experiment.

| Module | Question |
| --- | --- |
| `01_market_thickness` | How do participation, match quality and runtime change as the market grows? |
| `02_group_expansion` | How many unmatched students can join fixed pairs, with room for one or two newcomers per pair? |
| `03_anonymity` | Does changing student labels or request order change the recommendation? |
| `04_pareto_efficiency` | Can a complete reassignment improve someone's utility without lowering anyone else's? |
| `05_individual_rationality` | How many matched students with a priced solo option would rather travel alone? |
| `06_pairwise_stability` | Can two students strictly improve by choosing the same feasible shared trip? |
| `07_strategy_proofness` | Can one student gain by misreporting one field, evaluated under their true constraints? |
| `08_coverage_target` | At what tested size does exact pair coverage reach the requested target? |

Each study writes `market_design/results/<module>.csv` and mirrors it to
standard output. A rerun replaces that study's CSV. Every CSV starts with
`students_per_evening`, `evenings` and `seed`, followed by the measures
specific to that study. Rates are fractions. Timing columns use seconds
and costs marked in euros use euros-equivalent where applicable.
Study 03 writes its illustrative symmetric example to standard error.
Study 01 can also write a chart with `--timing-plot` and Matplotlib.
Study 08 requires NetworkX and reports coverage without scoring trip quality.
If the target is above every measured rate, all target flags are false.

```powershell
python -m pip install networkx
Get-ChildItem .\market_design\*.py | Where-Object Name -Match '^\d{2}_' | Sort-Object Name | ForEach-Object {
    python -m "market_design.$($_.BaseName)"
    if ($LASTEXITCODE -ne 0) { throw "$($_.BaseName) failed." }
}
```

The files beginning with an underscore are shared code. `_result_csv.py`
handles output, `_trip_utility.py` scores shared and solo trips, and
`_property_experiment.py` runs the common experiment for studies 04–06.
The methods and results are summarized in the [main report](../report/main.tex).

## Interpreting the checks

Studies 04–07 use the same estimated costs and compare four assumed
companionship values. Study 05 excludes unpriced solo outcomes from its
comparison. Studies 04 and 06 rank an unpriced outside outcome below
feasible shared trips. Study 07 excludes utility comparisons when a required
solo cost is unavailable, and its gain rates cover the tested deviations.

Study 02 holds the original itinerary fixed and models seat availability
and taxi cost sharing. Study 03 separates changes in assignment from
changes in objective values. Study 08 identifies the first tested size to
reach the target, with the tested grid and simulated evenings determining
the precision of that estimate.
