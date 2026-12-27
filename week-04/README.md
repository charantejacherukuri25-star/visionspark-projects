# Week 04 – Evaluation and Decision Tree

## Overview
This folder contains the reproduced walkthroughs and the independent Wine decision-tree practical task.

## Folder contents
- `lesson.py` – reproduces the supplied Iris `GridSearchCV` walkthrough.
- `metrics_workshop.py` – reproduces the supplied confusion-matrix and regression-metrics example.
- `tree_depth.py` – compares Wine decision-tree depths 1, 3 and 5 on development folds.
- `decision_tree_lab.py` – complete independent task: stratified split, shallow/unrestricted comparison, depth/leaf-size grid search, final test evaluation, class-wise report, an example development-fold error, and separate regression metrics.
- `test_lab.py` – boundary and regression unit tests.
- `outputs/` – captured output from running each script.

## Environment and execution
Python 3.11 is recommended. From this folder:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
python lesson.py
python metrics_workshop.py
python tree_depth.py
python decision_tree_lab.py
python -m unittest test_lab.py
```

## Data provenance
The Iris and Wine datasets are built into scikit-learn (`sklearn.datasets.load_iris` and `load_wine`); no external data download is used. The regression examples are the small numeric arrays supplied in the lesson walkthrough. The boundary tests use small values created in `test_lab.py`.

## Split strategy and model selection
The independent Wine task uses stratified splitting with `random_state=42`: 80% development data and 20% final test data. The development portion is split again to show a 60/20/20 train/validation/test arrangement (106/36/36 rows). Five-fold cross-validation and `GridSearchCV` use only the 142-row development portion. Candidate parameters are:
- `max_depth`: 1, 2, 3, 4, 5, and `None` (unrestricted)
- `min_samples_leaf`: 1, 2, and 4
- scoring: macro F1; `cv=5`; `DecisionTreeClassifier(random_state=42)`

The final selected estimator is refitted by `GridSearchCV` on all development data and evaluated on the independent 36-row test set once. No scaling pipeline is needed for a decision tree because split thresholds are not scale-distance based.

## Actual results and observations
Results below were captured by running the scripts in the supplied Python environment; full console output is saved in `outputs/`.

### Wine depth comparison
| Max depth | Mean training macro-F1 | Mean development macro-F1 |
|---|---:|---:|
| 1 | 0.522 | 0.503 |
| 3 | 0.997 | 0.927 |
| 5 | 1.000 | 0.920 |

Depth 1 underfits: both training and development scores are low. Depth 5 fits the training folds perfectly but has a slightly lower development score than depth 3. This is evidence that more depth does not automatically improve generalization.

### Grid search and final test
The best grid configuration was `max_depth=3`, `min_samples_leaf=2`, with mean development CV macro-F1 **0.933**.

Final test confusion matrix (rows = actual class; columns = predicted class; label order 0, 1, 2):

```text
[[12  0  0]
 [ 0 14  0]
 [ 0   0 10]]
```

Final held-out test macro-F1: **1.000**. Per-class precision, recall and F1 were all **1.00** in this run (support: 12, 14 and 10).

There were no mistakes on this particular final test split. To still inspect a concrete class error without changing or tuning against the test set, the script also reports out-of-fold development predictions. One observed development-fold error was: actual `class_2` predicted as `class_1`. This indicates that these classes can be confused on some unseen development folds even though this particular final test split was classified correctly.

### Regression metrics
For actual `[12, 18, 24, 30]` and predictions `[10, 20, 22, 34]`:
- MAE = **2.500**
- RMSE = **2.646**
- R² = **0.8444**

### Supplied metrics workshop
The supplied binary example produces confusion matrix `[[3, 1], [2, 4]]`; MAE = 2.5, RMSE ≈ 2.646 and R² ≈ 0.8444.

## Why the final test set is not a tuning dataset
Repeatedly choosing parameters based on test performance leaks information from the test set into model selection. The resulting score becomes optimistically biased and no longer represents an independent estimate. Therefore, all candidate comparison and parameter selection happen using development folds; the final test set is reserved for one final evaluation after the configuration is fixed.

## Boundary and regression tests
`test_lab.py` checks zero events, a single event, zero/negative elapsed time, negative event counts, and regression metrics with duplicate values. The rate helper rejects invalid inputs instead of dividing by zero or returning a misleading value. Re-run the complete test suite after any code change:

```bash
python -m unittest test_lab.py
```
