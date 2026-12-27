"""Reproduction of the supplied Iris GridSearchCV walkthrough."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, stratify=y
)
search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    {"max_depth": [1, 2, 3, 5]},
    cv=5,
    scoring="f1_macro",
)
search.fit(X_train, y_train)
pred = search.predict(X_test)
print("Best parameters:", search.best_params_)
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print("Classification report:\n",
      classification_report(y_test, pred, zero_division=0))
