# RALPH Verification Loop Log

Tracks iterative verification runs (`python scripts/verify_all.py --phase N`) across Phases 0–7.

| Phase | Iteration | Failing Check | Root Cause | Fix Applied | Outcome |
|-------|-----------|---------------|------------|-------------|---------|
| 0 | 1 | None | - | - | PASS (3/3 checks) |
| 1 | 1 | None | - | - | PASS (5/5 checks) |
| 2 | 1 | None | - | - | PASS (6/6 checks) |
| 3 | 1 | None | - | - | PASS (7/7 checks) |
| 4 | 1 | None | - | - | PASS (8/8 checks) |
| 5 | 1 | None | - | - | PASS (10/10 checks) |
| 6 | 1 | None | - | - | PASS (11/11 checks) |
| 7 | 1 | None | - | - | PASS (14/14 checks) |
| 8 | 1 | None | - | - | PASS (17/17 checks) |
| Final | 1 | P7.1 `test_clean_data_rejects_non_binary_target` | `_make_synthetic_water_df(n_rows=10)` indexed rows 12/15/17 out of bounds | Changed synthetic test helper call to `n_rows=20` in `tests/test_pipeline.py` | FAIL -> Fixed |
| Final | 2 | None | - | - | PASS (17/17 checks, 17 pytest tests passed) |
| Bugfix (root `/`) | 1 | None | - | - | PASS (17/17 checks, 18 pytest tests passed, live `/` -> `/docs` verified) |
| Deploy (Render) | 1 | None | - | - | PASS (fresh `.venv_deploy` install + live `/`, `/health`, `/model-info`, `/predict` full & `ph=null` OK) |
