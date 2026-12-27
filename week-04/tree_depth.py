"""Wine dataset: compare depths 1, 3 and 5 using development folds."""
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("Depth | Mean train macro-F1 | Mean development macro-F1 | Dev std")
for depth in [1, 3, 5]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    scores = cross_validate(
        model, X_dev, y_dev, cv=5, scoring="f1_macro",
        return_train_score=True
    )
    print(f"{depth:>5} | {scores['train_score'].mean():.3f}"
          f"              | {scores['test_score'].mean():.3f}"
          f"                     | {scores['test_score'].std():.3f}")
print("Note: cross_validate test_score means each fold's validation score,")
print("not the independent final test split.")
