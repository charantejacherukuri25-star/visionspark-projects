"""Independent Week 04 task: tune and evaluate a Wine decision tree."""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, cross_validate, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score

# 1) Stratified 60/20/20 split: final test data is isolated before tuning.
X, y = load_wine(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
)
print("Split sizes (train/dev-validation/test):",
      len(y_train), len(y_val), len(y_test))
print("Development data used for CV/grid search:", len(y_dev))

# 2) Compare shallow and unrestricted trees on identical development folds.
print("\nShallow vs unrestricted tree (5-fold CV on development data)")
for label, depth in [("shallow depth=1", 1), ("unrestricted", None)]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    scores = cross_validate(
        model, X_dev, y_dev, cv=5, scoring="f1_macro",
        return_train_score=True
    )
    print(f"{label}: train macro-F1={scores['train_score'].mean():.3f}, "
          f"development macro-F1={scores['test_score'].mean():.3f}")

# 3) Required comparison of depths 1, 3 and 5 on development folds.
print("\nRequired depth comparison (development folds)")
for depth in [1, 3, 5]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    scores = cross_validate(
        model, X_dev, y_dev, cv=5, scoring="f1_macro",
        return_train_score=True
    )
    print(f"depth={depth}: train={scores['train_score'].mean():.3f}, "
          f"dev={scores['test_score'].mean():.3f}")

# 4) Small depth/leaf-size grid; CV sees development data only.
param_grid = {
    "max_depth": [1, 2, 3, 4, 5, None],
    "min_samples_leaf": [1, 2, 4],
}
search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="f1_macro",
    n_jobs=-1,
)
search.fit(X_dev, y_dev)
print("\nCandidate results (mean development CV macro-F1)")
for params, mean_score in zip(search.cv_results_["params"],
                              search.cv_results_["mean_test_score"]):
    print(f"{params}: {mean_score:.3f}")
print("Selected parameters:", search.best_params_)
print("Best development CV macro-F1:", round(search.best_score_, 3))

# Explain a real development-fold class error using out-of-fold predictions.
oof_pred = cross_val_predict(
    DecisionTreeClassifier(**search.best_params_, random_state=42),
    X_dev, y_dev, cv=5
)
oof_wrong = np.flatnonzero(oof_pred != y_dev)
print("Development out-of-fold mistakes:", len(oof_wrong))
if len(oof_wrong):
    j = int(oof_wrong[0])
    names = load_wine().target_names
    print("Example development-fold error: actual",
          names[y_dev[j]], "was predicted as", names[oof_pred[j]])

# 5) Final held-out evaluation, performed once after configuration selection.
final_model = search.best_estimator_
test_pred = final_model.predict(X_test)
labels = [0, 1, 2]
cm = confusion_matrix(y_test, test_pred, labels=labels)
print("\nFINAL TEST CONFUSION MATRIX (rows=true, columns=predicted)")
print("Labels:", labels, "->", list(load_wine().target_names))
print(cm)
print("Final test macro-F1:", round(f1_score(y_test, test_pred,
                                           average="macro"), 3))
print("\nPer-class test scores")
print(classification_report(
    y_test, test_pred, labels=labels,
    target_names=load_wine().target_names, zero_division=0
))

# 6) Show one concrete error, if present, using original dataset row indices.
wrong = np.flatnonzero(test_pred != y_test)
if len(wrong):
    i = int(wrong[0])
    print("Example mistake: test-set position", i,
          "| actual class:", load_wine().target_names[y_test[i]],
          "| predicted class:", load_wine().target_names[test_pred[i]])
else:
    print("No test-set classification mistakes in this run.")

# 7) Separate small numeric regression example from the supplied workshop.
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
true = np.array([12., 18., 24., 30.])
estimate = np.array([10., 20., 22., 34.])
print("\nSeparate regression example")
print("Actual:", true.tolist())
print("Predicted:", estimate.tolist())
print("MAE:", round(mean_absolute_error(true, estimate), 3))
print("RMSE:", round(np.sqrt(mean_squared_error(true, estimate)), 3))
print("R2:", round(r2_score(true, estimate), 4))
