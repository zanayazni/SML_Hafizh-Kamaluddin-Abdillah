import os
import json
import pandas as pd
import mlflow
import mlflow.sklearn
import dagshub
import matplotlib.pyplot as plt
import seaborn as sns

from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from scipy.stats import randint

load_dotenv()

REPO_OWNER = os.getenv("DAGSHUB_REPO_OWNER")
REPO_NAME = os.getenv("DAGSHUB_REPO_NAME")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME")

dagshub.init(
    repo_owner=REPO_OWNER,
    repo_name=REPO_NAME,
    mlflow=True
)

def main():
    df = pd.read_csv("seattle-weather_preprocessing.csv")

    X = df.drop(columns=["weather"])
    y = df["weather"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    param_dist = {
        "n_estimators": randint(100, 500),
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": randint(2, 10),
        "min_samples_leaf": randint(1, 5),
        "max_features": ["sqrt", "log2"]
    }

    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=42),
        param_distributions=param_dist,
        n_iter=20,
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
        random_state=42
    )

    with mlflow.start_run(run_name="RandomForest_RandomSearch"):
        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        y_pred = best_model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        # MANUAL LOGGING
        mlflow.log_params(search.best_params_)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_weighted", f1)

        mlflow.sklearn.log_model(best_model, artifact_path="model")
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")

        mlflow.log_artifact("confusion_matrix.png")
        feature_importance = dict(
            zip(X.columns, best_model.feature_importances_)
        )

        with open("feature_importance.json", "w") as f:
            json.dump(feature_importance, f, indent=4)

        mlflow.log_artifact("feature_importance.json")

        print("Best Parameters:", search.best_params_)
        print("Accuracy:", acc)
        print("F1-score:", f1)


if __name__ == "__main__":
    main()
