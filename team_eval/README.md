# Team evaluation pipeline (midway replication, Elwin)

Copied unchanged from the team repository https://github.com/ebeetles/brick-dpo-local (commit `5f80daa`, Nov 20 2026),
so that all code behind the report is in one place. Written with Claude Code from the team's specification
(`SPEC.md`); AI use for this part is logged in `AI_USE.md`. Owner: Elwin Li.

It evaluates BrickGPT generations per sample (validity, stability, cost, shape statistics), aggregates them with
bootstrap 95% CIs, and writes the LaTeX tables and plots for the replication of BrickGPT's Table 1 (report App.
"Replication details"). Generation itself used `src/brickrl/run_baseline.py` and the notebooks in `notebooks/`.

- `midway/per_sample_eval.py`: per-build metrics (wraps BrickGPT-experiments' evaluation; `upstream_eval.py`)
- `midway/aggregate.py`, `stats.py`: bootstrap CIs; `tables.py`, `plots.py`, `results_md.py`: report tables/figures
- `midway/check_run.py`: validates a run directory before evaluation; `preview_builds.py`, `render.py`: build previews
- `tests/`: unit tests

Setup and usage: `make setup` (clones BrickGPT-experiments at the pinned commit into `third_party/`), then
`make eval RUN=runs/<run>` (see `Makefile`, `RUNS_README.md`). Run directories and prompt files are data and are not
included. Tests: from this folder, `python -m pytest tests` (55 pass on CPU; 4 need a full Gurobi licence or
matplotlib).
