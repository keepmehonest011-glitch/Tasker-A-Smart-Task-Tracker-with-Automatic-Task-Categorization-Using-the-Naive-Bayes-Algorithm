"""Train the TaskWise classifier, evaluate it on held-out data and save it."""
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from taskwise_common import CATEGORIES, build_pipeline, load_dataset, split_dataset


def main():
    df = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)
    print(f"Rows after cleaning: {len(df)} (train {len(X_train)}, test {len(X_test)})")
    print(df["category"].value_counts().to_string(), "\n")

    model = build_pipeline()
    model.fit(X_train, y_train)          # vectorizer is fitted on training text only

    predictions = model.predict(X_test)  # test data stays untouched until now
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}\n")
    print(classification_report(y_test, predictions, labels=CATEGORIES, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(CATEGORIES)
    print(confusion_matrix(y_test, predictions, labels=CATEGORIES))

    Path("model").mkdir(exist_ok=True)
    joblib.dump(model, "model/taskwise_model.joblib")
    print("\nSaved model/taskwise_model.joblib")


if __name__ == "__main__":
    main()
