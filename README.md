# Together — Designing a Matching Mechanism for Shared Student Mobility

Market Design final project (ECO_51057), École Polytechnique, 2026–2027.
Author: Inés Bafaluy.

Together is a Python research prototype for matching students returning to the Paris-Saclay campus after an evening out. It constructs feasible shared public-transport or taxi journeys and compares allocation rules. It is not a deployed mobility service.

The [project report](report/main.tex) presents the survey, mathematical model, experiments, economic interpretation and limitations.

## How the mechanism works

1. Generate synthetic evening requests from survey-calibrated distributions.
2. Screen unordered pairs by destination and origin proximity.
3. Construct feasible meeting points and shared trips subject to accepted modes, boarding deadlines, walking limits, waiting tolerances, detour limits and taxi budgets.
4. Select disjoint pairs, comparing a greedy baseline and six coverage-first lexicographic policies.
5. Recommend the allocation maximizing coverage, then first-choice satisfaction (consensus), then modeled utility. Evaluate coverage and trip quality against same-mode solo journeys.

The model uses a common campus destination, a default 500 m origin radius, a separate 500 m personal pickup-walk cap, a five-minute walk-start flexibility window and a 30-minute boarding window. The routed station-meeting limit is 200 m. See [configuration](simulation/config.py) and the report for the full assumptions.

The final survey has 61 respondents, including 22 campus residents whose usual origin is outside campus. The reported simulations retain the earlier 20-response calibration. First choices are sampled uniformly from acceptable modes; taxi budgets use a bounded Gaussian and waiting/detour tolerances use discrete empirical distributions.

## Repository guide

| Path | Purpose |
| --- | --- |
| `model/` | Trip requests, candidate construction, feasibility and utility |
| `matching/` | Greedy, maximum-coverage and lexicographic allocation |
| `simulation/` | Calibration, synthetic requests, routing experiments and metrics |
| `app/recommendations.py` | Recommended trips and alternatives |
| `market_design/` | Eight additional market design studies and CSV output |
| `data/` | Input data and meeting-point catalog |
| `tests/` | Tests of matching behavior and other implemented components |
| `report/main.tex` | Academic report |

## Run the prototype

Run commands from the repository root with a recent Python 3 interpreter. The basic estimated-routing experiment does not require a PRIM key. Install NetworkX for study 08 and Matplotlib if generating the optional timing chart.

```sh
python -m pip install networkx matplotlib
python -m simulation.experiments
python -m simulation.experiments --students 16 --trials 100 --seed 42 --pickup-radius 500
python -m simulation.experiments --students 16 --trials 100 --seed 42 --compare-radii
```

These commands run the demonstration, a seeded policy comparison and a radius sensitivity comparison (200, 500 and 1000 m). Use `--help` for available options. For exact experiment settings, consult the report and the corresponding study scripts.

### Routing

Estimated routing uses simplified walking and travel assumptions. PRIM routing uses Île-de-France Mobilités walking and public-transport itineraries; taxi fares and driving times remain simulated.

Set the environment variable `PRIM_API_KEY` locally (never commit it), then run, replacing the example date with a date covered by the API:

```sh
python -m simulation.experiments --students 16 --trials 1 --seed 42 --routing prim --start 2026-11-24T20:00 --show-routes
```

Live routing depends on API availability, quotas and timetable coverage; it need not reproduce historical itineraries.

## Market design evaluation

The eight numbered studies examine:

| Study | Question |
| --- | --- |
| 01 | Market thickness |
| 02 | Expansion of existing pairs into larger groups |
| 03 | Anonymity and tie-breaking |
| 04 | Pareto efficiency |
| 05 | Individual rationality |
| 06 | Pairwise stability |
| 07 | Strategy-proofness |
| 08 | Participation needed to reach a coverage target |

For example:

```sh
python -m market_design.05_individual_rationality --students 16 --trials 500 --seed 42
```

See the [market design study guide](market_design/README.md) for all commands, dependencies, defaults and interpretation. Studies write CSVs under `market_design/results/`; rerunning a study replaces its CSV.

## Checks and report

```sh
python -m compileall -q model matching simulation app tests market_design
python -m unittest discover -s tests
```

The report is written in LaTeX. From the `report/` directory, compile `main.tex` with a LaTeX distribution that includes the packages used in the source (run twice to resolve cross-references).

## Scope and limitations

- Survey responses are a convenience sample, and synthetic requests do not reproduce all correlations between preferences.
- Coverage measures recommendations, not confirmed or completed journeys.
- Individual rationality, stability, Pareto efficiency and strategy-proofness are not guaranteed by maximizing coverage.
- Companionship values used in the property checks are assumptions, not estimated preferences.
- Identity verification, companion preferences, mutual confirmation and other trust safeguards are proposed platform features, not guarantees of the implemented mechanism.
- Estimated routing and simulated taxi prices are approximations; real-world validation requires a pilot.

Keep raw survey exports and credentials out of version control; use the ignored `data/private/` directory for private survey data.
