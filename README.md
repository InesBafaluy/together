# Together

Together is a Market Design project about helping students find travel companions
or share a taxi. The Python prototype will turn student trip requests into
possible shared trips and compare ways to assign students to those trips.

This first commit is the project structure. Every Python file begins with a
docstring that explains its purpose. The two CSVs are empty placeholders.

## How a match will work

Suppose two students want to leave campus for the same station. The feasibility
check asks whether their departure windows overlap. If they do and the other
hard constraints pass, the pair becomes a candidate. Utility describes how
attractive that candidate is for each student. The matching algorithm decides
which groups to select when several candidates compete for the same student.

## File guide

| File | Role |
| --- | --- |
| `data/synthetic_users.csv` | Placeholder for generated trip requests. |
| `data/survey_responses.csv` | Placeholder for the survey input. Store real exports under `data/private/`, which Git ignores. |
| `model/users.py` | Describe one student's trip request. |
| `model/utility.py` | Score how attractive a feasible trip is for each student. |
| `model/feasibility.py` | Check whether a proposed group satisfies every hard constraint. |
| `model/candidates.py` | Generate groups that the matching algorithms can choose from. |
| `matching/greedy.py` | Build a baseline by choosing one compatible group at a time. |
| `matching/max_coverage.py` | Choose disjoint groups that cover as many students as possible. |
| `matching/lexicographic.py` | Optimize objectives in priority order. |
| `simulation/generate_users.py` | Generate fictional trip requests for experiments. |
| `simulation/experiments.py` | Run the algorithms on the same inputs for a fair comparison. |
| `simulation/metrics.py` | Measure outcomes such as match rate, waiting time, and detours. |
| `app/interactive_map.py` | Show example routes and proposed groups on an interactive map. |
| `tests/test_matching.py` | Check matching behavior using small examples with known outcomes. |

## Build order

1. **Student requests.** In `model/users.py`, agree on the fields, their units,
   and the meaning of one trip request. Sketch two fictional students by hand.
2. **Feasible trips.** Write down the hard constraints and decide how to generate
   candidate groups. Define which preferences affect utility.
3. **Matching.** Start with a greedy baseline. Use a tiny worked example to see
   when it can miss a better assignment. Then build maximum coverage and an
   optimizer that handles objectives in priority order.
4. **Evaluation.** Run the algorithms on the same synthetic scenarios and
   compare match rate, waiting time, and detours. Visualize example results.

For each file, we'll start with an example and explain the inputs, outputs, and
why each line is there before moving to the next file.

## Check the starter files

From the repository root, run:

```bash
python -m compileall -q model matching simulation app tests
```

This checks Python syntax in those folders. It becomes useful as we add code.
The starter uses Python's standard library and needs no additional packages.

### Compare pickup radii

Run the same seeded batches at 200 m, 500 m, and 1 km.

```sh
python -m simulation.experiments --students 16 --trials 5 --seed 42 --compare-radii
```

To use PRIM walking and public transport routes, set `PRIM_API_KEY` and add
`--routing prim --start 2026-11-24T20:00` (choose a date covered by PRIM).
Add `--show-routes` to show selected details for the first batch at each radius.
Taxi fares and driving times are simulated. Solo comparisons use the same mode
as the shared trip. First choices are sampled uniformly from each fictional
student's acceptable modes.
