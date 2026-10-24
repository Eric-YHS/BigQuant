# Project workflow

- Read `docs/STATUS.md` and `docs/OPEN_QUESTIONS.md` before continuing research.
- Run market-data calculations in the authorized GIFP BigQuant space. Keep raw market data and individual factor rows there; synchronize source code, public documentation and aggregate evaluation summaries.
- Obtain minute data through `datasources["bar1m"]` in every entrypoint. Align with the point-in-time official pool.
- After changing `src/gifp_factor/baseline.py`, run `python scripts/build_notebook.py`, `python scripts/build_candidates.py` and `python -m pytest -q`.
- After changing microstructure logic, add new experiment identifiers, run `python scripts/build_microstructure_candidates.py` and the relevant tests. Keep evaluated Notebooks and experiment source snapshots immutable.
- Evaluation scripts may use the authorized return table for retrospective statistics. Factor entrypoints derive their values from the authorized market-data mapping. Export aggregate evaluation records to the local project.
- The generated Notebook must carry its complete entrypoint and dependencies. Guard local debugging with `if __name__ == '__main__':`.
- Record each experimental direction, parameter choice, source hash, date range and actual official metrics. Separate exploratory comparisons from time-out-of-sample validation.
- Use source Bar timestamps causally and keep the documented closing-Bar availability question visible until resolved by the organizer.
- Save authentication state and personal coordination details under `.local/` or the ignored browser directory. Review any external publication separately from local research work.
