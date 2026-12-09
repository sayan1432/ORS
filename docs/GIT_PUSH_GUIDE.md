# Step-by-Step GitHub Push Guide (`C:\ORS`)

Generated from real `git log --oneline --reverse` history in `C:\ORS`.

---

## A. Commit Inventory (Chronological Order)

| Order | Short SHA | Commit Message | Phase / Tag |
|---|---|---|---|
| 1 | `2bb1ccc` | `Initial commit` | Base repository commit |
| 2 | `3ff0465` | `Initial commit` | Base repository commit |
| 3 | `c17fbd6` | `Merge remote and local repository` | Pre-project `origin/main` merge base |
| 4 | `b92081c` | `chore: track GSD .agent installation` | **Vendor commit** (`.agent/` GSD installation) |
| 5 | `d8d5142` | `phase 0: scaffold environment, tooling, and verify_all` | **Phase 0** |
| 6 | `d48c9d9` | `Initialize GSD project structure and Phase 0 scaffold` | Early **Phase 1** files (`src/config.py`, `src/data_utils.py`, `Data/README.md`, `01-01-PLAN.md`) |
| 7 | `751f7cc` | `phase 1: implement config, leakage-free data_utils, and dataset docs` | **Phase 1** completion + CodeRabbit fixes |
| 8 | `e4f0e91` | `phase 2: add EDA visualizations in src/plots.py` | **Phase 2** |
| 9 | `2d6ef59` | `phase 3: add leakage-safe pipelines and GridSearchCV tuning` | **Phase 3** |
| 10 | `e1f6026` | `phase 4: add evaluation, baseline comparison, and feature importance` | **Phase 4** |
| 11 | `6d097b9` | `phase 5: add train.py, predict.py, and serialized pipelines` | **Phase 5** |
| 12 | `42a898f` | `Clean repo` | **Lumped commit** (**Phase 6** notebook + **Phase 7** tests/README) |
| 13 | `16eafb3` | `phase 7: add tests, README and final verification` | **Phase 7** review log completion |
| 14 | `0cf0254` | `phase 8: add FastAPI prediction service with tests` | **Phase 8** |
| 15 | `d7b0a56` | `fix: address final CodeRabbit review` | **Fix commit** (final whole-repo CodeRabbit review fixes & regenerated artifacts) |
| 16 | `HEAD` | `docs: add step-by-step GitHub push guide` | **Docs commit** (this guide; pushed via `git push -u origin main`) |

---

## B. One-Time GitHub Setup (PowerShell at `C:\ORS`)

1. On GitHub, create an **EMPTY** repository (do **not** initialize with a README, `.gitignore`, or license).
2. In PowerShell at `C:\ORS`, verify branch name and configure `origin` if you are pushing to a brand-new remote (replace `<YOUR_GITHUB_REPO_URL>` with your repository URL):

```powershell
cd C:\ORS
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git remote -v
```

> If `origin` already points to your existing GitHub remote, check it with `git remote -v` (or update it with `git remote set-url origin <YOUR_GITHUB_REPO_URL>`).

---

## C. Step-by-Step Push (One Commit at a Time)

Run each numbered block in chronological order and verify on GitHub before proceeding to the next block. (If `c17fbd6` is already on `origin/main`, blocks 1–3 will report `Everything up-to-date`.)

### 1. Base commit (`2bb1ccc`)
```powershell
git push origin 2bb1ccc:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 2. Base commit (`3ff0465`)
```powershell
git push origin 3ff0465:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 3. Merge base (`c17fbd6`)
```powershell
git push origin c17fbd6:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 4. Vendor `.agent/` GSD commit (`b92081c`)
```powershell
git push origin b92081c:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 5. Phase 0 — Scaffold, environment, and `verify_all.py` (`d8d5142`)
```powershell
git push origin d8d5142:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 6. Early Phase 1 files (`d48c9d9`)
```powershell
git push origin d48c9d9:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 7. Phase 1 — Data loading, inspection, and cleaning (`751f7cc`)
```powershell
git push origin 751f7cc:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 8. Phase 2 — EDA visualizations (`e4f0e91`)
```powershell
git push origin e4f0e91:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 9. Phase 3 — Leakage-safe pipelines and CV tuning (`2d6ef59`)
```powershell
git push origin 2d6ef59:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 10. Phase 4 — Evaluation, comparison table, and feature importance (`e1f6026`)
```powershell
git push origin e1f6026:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 11. Phase 5 — Training script, predict CLI, and saved models (`6d097b9`)
```powershell
git push origin 6d097b9:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 12. Phase 6 + Phase 7 lumped commit (`42a898f`)
```powershell
git push origin 42a898f:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 13. Phase 7 — Review log & verification completion (`16eafb3`)
```powershell
git push origin 16eafb3:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 14. Phase 8 — FastAPI prediction service & tests (`0cf0254`)
```powershell
git push origin 0cf0254:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 15. Fix commit — Final whole-repo CodeRabbit review fixes (`d7b0a56`)
```powershell
git push origin d7b0a56:refs/heads/main
```
Check on GitHub that this phase's files appeared, then continue.

### 16. Final branch tracking & optional release tag
```powershell
git push -u origin main
```
Optionally tag the verified release:
```powershell
git tag v1.0
git push origin v1.0
```

---

## D. Important Notes

- **First-push authentication:** On Windows, GitHub (via Git Credential Manager) will open a browser sign-in window on your first push if your session is not already cached.
- **Excluded files:** `.venv/` and `data/water_potability.csv` are intentionally git-ignored and **not** pushed. Collaborators follow [README.md](../README.md) to download Kaggle's *Water Potability* CSV into `data/water_potability.csv` and recreate `.venv`.
- **Large file checks (> 100 MB GitHub limit / > 50 MB warning):**
  - Check tracked blobs before pushing:
    ```powershell
    git rev-list --objects --all | git cat-file --batch-check="%(objecttype) %(objectname) %(objectsize) %(rest)" | Where-Object { $_ -match "^blob " } | Sort-Object { [int64]($_ -split " ")[2] } -Descending | Select-Object -First 10
    ```
  - In this repository, `models/best_model.joblib` and `models/random_forest.joblib` are **~17.9 MB** each—well below GitHub's 50 MB warning threshold and 100 MB hard limit, so standard `git push` handles them cleanly without Git LFS.

---

## E. Fallback: Rebuilding Clean Per-Phase History on a New Branch

Because `d48c9d9` (early Phase 1 files) and `42a898f` (`Clean repo`, combining Phase 6 and Phase 7) lumped files together, you can optionally rebuild a strictly 1-commit-per-phase history on a new branch from `b92081c` (keeping `main` untouched) by checking out files from `main` in phase order:

```powershell
git checkout -b clean-phases b92081c
```

| Phase | Paths to `git checkout main -- <paths>` and `git add` | Commit Message |
|---|---|---|
| Phase 0 | `.coderabbit.yaml .gitignore requirements.txt RALPH_LOG.md REVIEW_LOG.md scripts/verify_all.py src/__init__.py tests/__init__.py models/.gitkeep notebooks/.gitkeep reports/figures/.gitkeep .planning/PROJECT.md .planning/config.json .planning/phases/00-scaffold-env-tooling/` | `phase 0: scaffold ORS project, tooling and verify script` |
| Phase 1 | `src/config.py src/data_utils.py Data/README.md .planning/phases/01-data-loading-cleaning/` | `phase 1: data loading, inspection and leak-free cleaning` |
| Phase 2 | `src/plots.py reports/figures/class_balance.png reports/figures/missing_values.png reports/figures/feature_distributions.png reports/figures/boxplots_by_potability.png reports/figures/correlation_heatmap.png reports/figures/feature_vs_target_means.png .planning/phases/02-visualization/` | `phase 2: add EDA visualizations` |
| Phase 3 | `src/pipelines.py .planning/phases/03-pipelines-cv-tuning/` | `phase 3: add leakage-safe pipelines and CV tuning` |
| Phase 4 | `src/evaluate.py reports/model_comparison.csv reports/metrics.json reports/feature_importance.csv reports/figures/confusion_matrices.png reports/figures/roc_curves.png reports/figures/tree_feature_importance.png reports/figures/permutation_importance.png .planning/phases/04-evaluation-feature-importance/` | `phase 4: add evaluation, comparison table and feature importance` |
| Phase 5 | `src/train.py src/predict.py models/ .planning/phases/05-train-predict-models/` | `phase 5: add training script, saved models and predict CLI` |
| Phase 6 | `src/build_notebook.py notebooks/water_potability_analysis.ipynb .planning/phases/06-notebook/` | `phase 6: build and execute analysis notebook` |
| Phase 7 | `tests/test_pipeline.py README.md .planning/phases/07-tests-readme/` | `phase 7: add tests, README and final verification` |
| Phase 8 | `api/ tests/test_api.py scripts/verify_all.py requirements.txt README.md .planning/ .planning/phases/08-fastapi-backend/ RALPH_LOG.md REVIEW_LOG.md docs/GIT_PUSH_GUIDE.md` | `phase 8: add FastAPI prediction service with tests` |
