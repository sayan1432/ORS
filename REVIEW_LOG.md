# CodeRabbit & Review Gate Log

Tracks independent review findings and triage decisions at the end of each phase.

| Phase | Reviewer | Finding | Decision | Reason / Action |
|-------|----------|---------|----------|-----------------|
| 0 | CodeRabbit CLI | Minor: Reject notebooks with no code cells in `scripts/verify_all.py` (P6) | Fixed | Added `code_cells == 0` guard in `check_p6` |
| 0 | CodeRabbit CLI | Minor: Require comparison rows for all three expected models in `scripts/verify_all.py` (P4) | Fixed | Verified presence of `logistic_regression`, `decision_tree`, `random_forest`, and dummy baseline in `check_p4` |
| 1 | CodeRabbit CLI | Major: Deduplicate rows after range normalization and target conversion in `src/data_utils.py` | Fixed | Moved `drop_duplicates()` after range normalization and target casting to prevent post-cleaning duplicates across splits |
| 1 | CodeRabbit CLI | Minor: Convert infinite measurements (`+/-inf`) to NaN in `src/data_utils.py` | Fixed | Added `~np.isfinite(series)` check in `clean_data` so `+inf`/`-inf` become `np.nan` |
| 2 | CodeRabbit CLI | No new findings (8 files reviewed) | Passed | Clean review of `src/plots.py` and Phase 2 docs |
| 3 | Manual Review (CodeRabbit unavailable: free CLI limit reached - 3/3 included reviews used) | Checked `src/pipelines.py` for leakage, CV stratification, param grids, step names, `random_state=42`, type hints, and docstrings | Passed | No bugs, leakage, or metric issues found; all 3 pipelines encapsulate imputation/scaling inside CV folds |
| 4 | Manual Review (CodeRabbit unavailable: free CLI rate limit window active) | Checked `src/evaluate.py` and `src/plots.py` for test-set leakage in model selection, metric edge cases, and `exp` overflow in `decision_function` fallback | Fixed | Added `np.clip(..., -500.0, 500.0)` before `np.exp(-scores)` in `evaluate_model`; verified best model selected strictly on training CV F1 |
| 5 | Manual Review (CodeRabbit unavailable: free CLI rate limit window active) | Checked `src/train.py` split-before-fit ordering, `src/predict.py` unknown-key validation, `None`/NaN handling, and mandatory disclaimer output | Passed | Verified `split_data` precedes all fitting, unknown keys raise `ValueError`, `None` imputes cleanly, and `DISCLAIMER_TEXT` always prints |
