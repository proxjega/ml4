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

## Dataset meaning

`A28.csv` is a **subset** of the UCI *Sensorless Drive Diagnosis* dataset. The data is used to
diagnose the state of an electric drive from the motor current signals. One row is one
measurement / drive-state case.

- **Original UCI set:** 58 509 objects, 11 equally sized drive-state classes (`Class_1`–`Class_11`).
  The currents were measured in two phases under different operating conditions (different speeds,
  load moments and load forces).
- **This assignment's file is not the full set:** it has 4500 objects and only 3 of the 11 classes
  (`Class_1`, `Class_2`, `Class_3`, 1500 each). Draw conclusions only about these 3 classes.
  Do not compare the results directly with published results on the full 11-class set. Do not
  claim the model generalizes to the other drive states.
- **Features:** generated with Empirical Mode Decomposition (EMD). The first three intrinsic mode
  functions (IMF) and the residual of the two phase currents were taken, and statistical
  characteristics of those sequences were computed (mean, standard deviation, skewness,
  kurtosis, etc.). In this file they are named `V01`–`V48`.
- **No physical names per feature:** UCI gives no reliable one-to-one mapping from each `V` column
  to a physical name and unit. Do not invent a physical interpretation for individual features
  (e.g. "V07 is the phase-2 IMF1 kurtosis") in code, comments, plots or the report. Treat them as
  numeric signal descriptors. Feature-importance results (section 4) are reported by `V` name only.
- **No fault names per class:** UCI gives the classes only as numbers, without semantic fault
  names. Refer to them as `Class_1`–`Class_3` (drive states) and do not invent fault meanings.
- The input errors fixed in section 1 (the `value=` prefix in `V01`, non-numeric `V12` tokens,
  values with too many significant digits) and the missing values are specific to the assignment
  copy. The original UCI file has no missing values.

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
4. `POŽYMIŲ ATRANKA`: feature selection. Rank the features by how much they influence the class
   (learned on training data only), choose the number of features `k` by CV for each classifier,
   repeat the classification with the selected features and compare it with the all-features
   model from section 3. See "Feature selection" below.
5. `KLASIFIKATORIŲ PALYGINIMAS`: comparison of the group's classifiers and error analysis.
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
| 4 | `exports/pozymiu_atranka/` | `pozymiu_svarba.csv` + bar chart (mRMR feature ranking on the whole training set), `k_cv.csv` + one figure (CV macro-F1 mean ± SD vs. `k` for all three classifiers), `k_bendras.csv` (one row per `k`: each classifier's CV macro-F1 mean ± SD, their average and average SD, and the common `k` chosen with `select_best_index`), `visi_vs_atrinkti.csv` (all vs. selected features: CV and test metrics for each classifier). Per-classifier subfolders `knn/`, `naive_bayes/`, `forest_ri/` hold only the `k` grid CV results (`cv_deriniai.csv`, `geriausias_derinys.csv` = the classifier's own best `k`). The repeated classification with the common `k = 10` and the section 3 hyperparameters goes to `pakartotinis_klasifikavimas/<algoritmas>/` (`knn/`, `naive_bayes/`, `forest_ri/`): the kept features (`atrinkti_pozymiai.csv`) and the test outputs (test metrics, accuracy, confusion matrix, ROC/PR) |
| 5 | `exports/palyginimas/` | summary table of all classifiers, per-class metrics, confusion matrices, ROC/PR comparison, misclassified examples |

In sections 3 and 4, each classifier's functions write only to that classifier's subfolder
(e.g. `out_dir='exports/individualus_tyrimas/knn'`, `out_dir='exports/pozymiu_atranka/knn'`,
`out_dir='exports/pozymiu_atranka/pakartotinis_klasifikavimas/knn'`).
The exceptions are the section 4 tables and figures that compare all vs. selected features or
show `k` for all classifiers: they go to `exports/pozymiu_atranka/`. Results that compare the
classifiers with each other go to section 5 (`exports/palyginimas/`).

When starting a section, create its folder (`os.makedirs(out_dir, exist_ok=True)`) and use it
instead of reusing another section's folder.

## Fixed choices (shared group protocol)

All group members must get identical splits, so these values are fixed:

- **Features:** keep **all original features and all classes** in sections 1–3. No correlation or
  variance-based feature removal (unlike lab 3). Feature selection happens only in section 4,
  inside the pipeline (see "Feature selection").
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

## Feature selection (section 4)

Goal: find the features that influence the class the most and repeat the classification with
them only.

- **Method:** mRMR (minimum Redundancy Maximum Relevance) filter, greedy forward selection.
  At each step it picks the feature with the highest relevance − redundancy:
  - relevance = MI with the class (`mutual_info_classif`, `random_state=42`) divided by the class
    entropy H(Y), so it lies in [0, 1];
  - redundancy = mean |Spearman ρ| with the features already chosen (0 for the first feature);
  - the first `k` features in the selection order are kept.

  Why mRMR and not a univariate filter (e.g. plain MI with `SelectKBest`):
  - the training set has groups of near-identical features (V07–V09, V10–V12, V19–V24,
    Spearman ρ ≥ 0.999), and these groups have the highest MI with the class. A univariate filter
    fills a small `k` with copies of the same signal; mRMR penalizes redundancy;
  - it captures nonlinear dependencies and does not depend on the classifier, so all three
    classifiers use the same selector;
  - Spearman ρ is rank-based, so it is resistant to the outliers kept in the data.

  Redundancy is handled only inside mRMR: do not remove features by correlation or variance
  before selection.
- **Pipeline:** insert the selector as step `('select', ...)` right before `clf`:
  `SimpleImputer → RobustScaler → select → clf` (Forest-RI: `SimpleImputer → select → clf`).
  Build it from section 3's chosen pipeline (`search.best_estimator_` params) or with
  `build_pipeline`, never by selecting columns of `X_train` / `X_test` by hand.
- **Number of features:** `select__k` ∈ {2, 3, 5, 10, 15, 20, 25, 30, 40, 48}, where 48 = all features
  (the section 3 baseline). Tune `k` with `GridSearchCV(scoring='f1_macro')` on the same `cv` object
  and the same selection rule (`select_best_index`). Keep the classifier's hyperparameters fixed at
  the values chosen in section 3. If the best `k` lands on the edge, refine the grid around it.
- **Common `k` for the classification after selection: `k = 10`.** So that the classifiers are
  compared on the same feature set, all three use the same `k`. It is chosen in `k_bendras.csv`
  (`export_common_k`) with `select_best_index` applied to the average of the three classifiers' CV
  macro-F1 means and SDs: `k` = 10, 20 and 25 have the highest average (0.9993), and `k = 10` has
  the smallest average SD (0.0007). The kept features are the first 10 in the mRMR order:
  V20, V08, V11, V21, V09, V19, V07, V23, V12, V22. The final selected-feature models (test
  outputs, `visi_vs_atrinkti.csv`, section 5 summary) use `select__k = 10` for every classifier;
  each classifier's own best `k` (kNN 5, Naive Bayes 20, Forest-RI 48) is only reported from CV.
- **Repeated classification:** the classifiers' hyperparameters are **not tuned again**. Each
  final model uses exactly the hyperparameters chosen in section 3 plus `select__k = 10`, is
  refit once on all of `X_train` and evaluated once on `X_test`. Its outputs go to
  `exports/pozymiu_atranka/pakartotinis_klasifikavimas/<algoritmas>/`, separately from the `k`
  grid results in `exports/pozymiu_atranka/<algoritmas>/`.
- **Feature ranking for the report:** run mRMR once on the whole `X_train` (after imputation and
  scaling) and export every feature in selection order with its mRMR score, relevance and
  redundancy, plus a bar chart. Also report which features the final model of each classifier
  kept (`best_estimator_.named_steps['select'].get_support()`). No separate univariate MI ranking
  is exported.
- **All vs. selected:** for each classifier, report CV macro-F1 mean ± SD and test accuracy,
  macro-F1 and balanced accuracy with all 48 features (from section 3) and with the selected `k`
  features, in one table. Decide whether selection helps from the **CV** results, not the test.
  The test set is only used to report the final selected-feature model once.
- The selected-feature final model gets the same test outputs as in section 3 (see "Required
  metrics and plots").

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
- **Feature selection** uses the class labels, so it must be learned only from training data, like
  imputation and scaling: inside the pipeline, from the training part of each CV fold, and from the
  whole training set for the final model. Never rank or select features on the full dataset or
  on `X_test`: that leaks test labels and gives an optimistic score.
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
- **Section 4:** `mrmr_ranking(X, y)` implements the greedy mRMR order and scores.
  `MRMRSelector(k)` is the sklearn selector step built on it (`SelectorMixin`): `fit` computes the
  full mRMR order on the data it gets, `get_support()` keeps the first `k`. Fitted attributes:
  `order_` (feature indices in selection order), `relevance_` (per original feature),
  `redundancy_` and `scores_` (in `order_` order). `rank_features(X_train, y_train)` exports the
  mRMR ranking with the same selector.
  `tune_feature_selection(search.best_estimator_, name, X_train, y_train, cv)` builds the
  selection pipeline with `build_selection_pipeline` (copies of section 3's chosen steps,
  `MRMRSelector` inserted as step `select` before `clf`) and tunes `select__k` over `K_GRID` with
  `tune_classifier` (CV only, no test). It returns the `GridSearchCV` object.
  `export_common_k(sel_searches)` writes `k_bendras.csv` and returns the common `k` (10).
  `fit_selected_model(sel_search, name, k, X_train, y_train, X_test, y_test)` refits a clone of the
  selection pipeline with `select__k = k` on all of `X_train`, saves `atrinkti_pozymiai.csv` (kept
  features in mRMR order) and evaluates once on the test set, all in
  `exports/pozymiu_atranka/pakartotinis_klasifikavimas/<name>/`. It returns
  `(model, test_res, selected_features)`. `evaluate_final_model(model, ...)` takes a fitted
  pipeline (section 3 passes `search.best_estimator_`).
  `export_feature_selection_summary(base_searches, base_tests, sel_searches, sel_tests, k_common,
  y_test)` takes dicts keyed by classifier name (`knn`, `naive_bayes`, `forest_ri`) and writes
  `k_cv.csv` / `k_cv.png` and `visi_vs_atrinkti.csv` (all 48 vs. the common `k`). Add every
  classifier to these dicts.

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

Section 5 additionally requires:

- a summary table with one row per classifier: chosen parameters, CV macro-F1 mean ± SD, test
  macro-F1 and balanced accuracy, plus the chosen `k` and the test macro-F1 with the selected
  features from section 4;
- per-class metrics for each classifier, shown separately;
- at least 5 misclassified test objects (if that many exist) with their original index, feature
  values, true and predicted class, for the error analysis.

## Comparing variants in one figure

When comparing parameter values or classifiers, put all variants side by side **in one figure**
(subplots or overlaid curves), not in a separate file per variant. For example, there should be one
ROC figure with a panel per class showing all classifiers, and one figure with all confusion
matrices. The metrics for all variants go into one CSV table.
