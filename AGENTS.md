# AGENTS.md

## Project overview

This repository is for a **machine learning course assignment, lab 4: classification**
([4_uzduotis_Klasifikavimas_2026.pdf](4_uzduotis_Klasifikavimas_2026.pdf)). The main script is
[lab4_tyrimas.py](lab4_tyrimas.py). It classifies the `A28.csv` dataset (4500 objects, 48 features
`V01`–`V48`, target `class` with 3 balanced classes `Class_1`, `Class_2` and `Class_3`), tunes
classifier hyperparameters with cross-validation, evaluates on a held-out test set and exports
plots and tables. Comments, printed output and file names are in Lithuanian. Keep them that way.

[lab3_tyrimas.py](lab3_tyrimas.py) is the previous lab (clustering). Use it only as a reference for
the data-loading code. Do not import from it, and do not copy its preprocessing as-is (see
"Leakage rules" below).

Run it with:

```bash
python lab4_tyrimas.py
```

## Code structure: sections

The script is divided into numbered sections marked by banner comments:

```python
# ==============================================================================
# N. SECTION TITLE
# ==============================================================================
```

Sections:

1. `DUOMENŲ PARUOŠIMAS`: loading and describing the data. Parse `V01` (`value=` prefix), convert
   to numbers, fix units and clear input errors, remove duplicates **before** splitting, report
   objects, features, class frequencies and data-quality problems (missing values, duplicates,
   outliers).
2. `METODIKA`: the shared comparison protocol. Stratified 80/20 train/test split, the 5-fold
   `StratifiedKFold` on the training set, the preprocessing pipeline (imputation + scaling), the
   choice of the primary metric and the shared evaluation helpers (metrics, confusion matrix,
   ROC/PR curves).
3. `INDIVIDUALUS KLASIFIKATORIAUS TYRIMAS`: the individual classifier study. Default parameters
   vs. parameters chosen by CV (search bounds + criterion), CV mean ± SD for every combination,
   then a final refit on the whole training set and evaluation on the test set.
4. `KLASIFIKATORIŲ PALYGINIMAS`: comparison of the group's classifiers and error analysis.
   Summary table, per-class metrics, confusion matrices, ROC/PR curves and misclassified objects.

Rules:

- **Put every new function into the section it logically belongs to.** Do not append code at the end
  of the file or create catch-all helper areas. A helper used by several sections goes into the
  earliest section that uses it. For example, metric and plotting helpers go into section 2.
- Keep the banner comment format and numbering. Add a new section only if the work does not fit
  any existing one.
- The `if __name__ == '__main__':` block is also divided by section comments (`# 1 skyrius`,
  `# 2 skyrius`, …). Calls for each section go under the matching comment, in section order.
  Keep this structure when adding or changing calls.

## Exports

All outputs go under `exports/`, with **one folder per section**. Each section's functions write only
to their own folder, passed as an `out_dir` / `out_path` default argument:

| Section | Folder | Typical contents |
|---|---|---|
| 1 | `exports/duomenys/` | `A28_cleaned.csv` (cleaned data with `ID`, NaNs not imputed), `duomenu_aprasas.csv` (features, classes, frequencies, balance, outliers, duplicates). Missing-value / input-error counts are only printed, not exported |
| 2 | `exports/metodika/` | `imciu_indeksai.csv` (ID → train/test set and CV fold), `imciu_proporcijos.csv` (class proportions of every set and fold) |
| 3 | `exports/individualus_tyrimas/<algoritmas>/` | one subfolder per classifier: `knn/`, `naive_bayes/`, `forest_ri/`. Each holds CV grid results (mean ± SD), default vs. tuned table, test metrics, ROC/PR, confusion matrix |
| 4 | `exports/palyginimas/` | summary table of all classifiers, per-class metrics, confusion matrices, ROC/PR comparison, misclassified examples |

In section 3, each classifier's functions write only to that classifier's subfolder
(e.g. `out_dir='exports/individualus_tyrimas/knn'`). Results that combine several classifiers go to
section 4 (`exports/palyginimas/`).

When starting a section, create its folder (`os.makedirs(out_dir, exist_ok=True)`) and use it
instead of reusing another section's folder.

## Fixed choices (shared group protocol)

All group members must get identical splits, so these values are fixed:

- **Features:** keep **all original features and all classes**. No correlation or variance-based
  feature removal (unlike lab 3).
- **Split:** `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`. The test set keeps
  the original class proportions and is used **only once**, for the final model.
- **CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set. Use
  the same fold object for every classifier and every parameter combination.
- **Indices:** save the train/test indices and the fold indices to `exports/metodika/` so the split
  can be reproduced.
- **Primary metric: macro-F1.** All classes are equally important and balanced. Use it for
  `GridSearchCV(scoring='f1_macro')` and model selection. Balanced accuracy is not the primary
  metric (it ignores precision and nearly equals accuracy on balanced classes).
- **Selection rule:** pick the combination with the highest CV mean macro-F1. If other combinations'
  means differ from it by less than its SD, prefer the one with the smallest SD. The default
  `refit=True` only takes the highest mean, so implement this rule with a `refit` callable (or
  choose the parameters from `cv_results_` and refit a clone on all of `X_train`).
- **Seeds:** use `random_state=42` everywhere randomness appears.

## Classifiers

The group studies exactly three classifiers, one per member. Each one goes through the same
section 3 procedure: defaults vs. CV-tuned parameters, then the final test.

| Classifier | sklearn class | Export subfolder | Scaling | Starting search grid |
|---|---|---|---|---|
| kNN | `KNeighborsClassifier` | `knn/` | `RobustScaler` (required: distances depend on scale) | `n_neighbors`: 1–51 (odd), `weights`: `uniform` / `distance`, `metric`: `euclidean` / `manhattan` |
| Naive Bayes | `GaussianNB` | `naive_bayes/` | `RobustScaler` (does not change the result, but keeps the pipelines identical) | `var_smoothing`: `np.logspace(-12, -2, 11)` |
| Forest-RI | `RandomForestClassifier` | `forest_ri/` | none (single-feature splits do not depend on scale) | `n_estimators`: 100 / 300 / 500, `max_features`: `sqrt` / `log2` / 0.3 / 0.5, `max_depth`: `None` / 10 / 20, `min_samples_leaf`: 1 / 3 / 5 |

- **Forest-RI** is Breiman's random forest with random input selection: the best split at each
  node comes from a random subset of the original features. This is what sklearn's
  `RandomForestClassifier` does. Do not implement Forest-RC (random linear combinations of features).
- All three pipelines contain the same `SimpleImputer(strategy='median')`.
- Use `random_state=42` for `RandomForestClassifier`.
- The grids are starting points. If the best value lands on the edge of a grid, widen the grid and
  record the final search bounds in the CSV / report.

## Leakage rules: preprocessing only inside the pipeline

Imputation and scaling parameters must be learned **only from training data**: from the training
part of each CV fold during tuning, and from the whole training set for the final model.
Therefore:

- **Always wrap preprocessing and the classifier in one `sklearn.pipeline.Pipeline`**, e.g.
  `Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', RobustScaler()), ('clf', ...)])`,
  and pass the pipeline to `GridSearchCV` / `cross_validate`. Never fit an imputer or scaler on the
  full dataset before splitting.
- **Never use the class label to impute.** Lab 3 filled missing values with the per-class median,
  which is not allowed here.
- **Scaling:** use `RobustScaler` (median / IQR) for scale-sensitive methods (kNN, SVM, logistic
  regression, etc.). For tree-based methods scaling is optional; if it is used, keep the same
  `RobustScaler`.
- **Outliers:** treated as real rare objects and **kept** (no removal, no clipping). `RobustScaler`
  and median imputation are chosen to be resistant to them. Never remove real rare objects from the
  test set to improve the score.
- **Balancing:** the classes are balanced, so first evaluate without balancing. If balancing is
  studied, it must happen only in the CV training part (`imblearn.pipeline.Pipeline`).
- Create a fresh, unfitted estimator for every parameter combination and CV iteration
  (`GridSearchCV` / `clone` do this).
- Do not include `class` in the features.

### Implementation in `lab4_tyrimas.py` (already done, reuse it)

- **Section 1:** `load_and_clean()` handles only rule-based fixes before the split: it strips
  the `V01` prefix, turns the non-numeric `V12` tokens into NaN, turns input errors (values with more
  than 5 significant digits in `V05`, `V07`, `V21`, `V31`, `V37`) into NaN and drops the 45 duplicates. It
  does **not** impute or scale. NaNs stay in `X` (253 values, 0.12 %), and the DataFrame index is
  the object `ID` (row in `A28.csv`). After cleaning: n = 4455 (1485 per class), train 3564 /
  test 891, CV folds 4 × 713 + 1 × 712.
- **Section 2:** `split_data(X, y)` returns `X_train, X_test, y_train, y_test, cv`. Pass this `cv`
  object to every `GridSearchCV` / `cross_validate`. Do not create another split.
- **Section 2:** `build_pipeline(clf, scale=True)` builds
  `SimpleImputer(median) → RobustScaler → clf` (`scale=False` drops the scaler).
  `make_pipelines()` returns the default pipelines `{'knn', 'naive_bayes', 'forest_ri'}`, and its
  keys match the section 3 export subfolders. **Always get the model from these functions**. Never
  impute or scale `X_train` / `X_test` by hand. Pass the pipeline with the **raw** (NaN-containing) data.
- Classifier parameters in a `GridSearchCV` grid need the `clf__` prefix, e.g.
  `{'clf__n_neighbors': [...], 'clf__weights': [...]}`.
- For the final model, use `GridSearchCV(..., refit=True)` (or refit a clone on all of `X_train`).
  That refits the imputer and scaler on the whole training set. Then call `predict` /
  `predict_proba` on the raw `X_test` once.

## Required metrics and plots

For every final model on the test set:

- overall accuracy, macro-F1, balanced accuracy;
- per-class precision, recall, F1 and support (`classification_report` → CSV);
- confusion matrix (figure + CSV);
- ROC and PR curves from `predict_proba` (or `decision_function`), **one-vs-rest for each class**,
  with ROC-AUC and PR-AUC. **PR-AUC uses the trapezoidal rule** (`sklearn.metrics.auc(recall, precision)`),
  not `average_precision_score`. Random-classifier baselines: ROC-AUC = 0.5, PR-AUC ≈ 0.33
  (the positive class is about a third of the objects).

Do not report specificity or G-mean: they are meant for imbalanced problems, and this dataset has
no minority class.

For CV results: mean ± SD of the primary metric for every parameter combination (CSV).

Section 4 additionally requires:

- a summary table with one row per classifier: chosen parameters, CV macro-F1 mean ± SD, test
  macro-F1 and balanced accuracy;
- per-class metrics for each classifier, shown separately;
- at least 5 misclassified test objects (if that many exist) with their original index, feature
  values, true and predicted class, for the error analysis.

## Comparing variants in one figure

When comparing parameter values or classifiers, put all variants side by side **in one figure**
(subplots or overlaid curves), not in a separate file per variant. For example, there should be one
ROC figure with a panel per class showing all classifiers, and one figure with all confusion
matrices. The metrics for all variants go into one CSV table.
