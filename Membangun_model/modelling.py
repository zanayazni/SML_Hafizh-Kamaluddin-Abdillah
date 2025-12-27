import pandas as pd
import mlflow
import mlflow.lightgbm
import mlflow.sklearn
import mlflow.xgboost

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


def load_data():
    df = pd.read_csv("seattle-weather_preprocessing.csv")

    X = df.drop(columns=["weather"])
    y = df["weather"]

    return train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )


def train_lightgbm(X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name="LightGBM"):
        mlflow.lightgbm.autolog()

        model = LGBMClassifier(
            random_state=42,
            n_estimators=100
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        print("[LightGBM]")
        print("Accuracy:", acc)
        print("F1:", f1)


def train_random_forest(X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name="RandomForest"):
        mlflow.sklearn.autolog()

        model = RandomForestClassifier(
            random_state=42,
            n_estimators=200,
            max_depth=None
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        print("[Random Forest]")
        print("Accuracy:", acc)
        print("F1:", f1)


def train_xgboost(X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name="XGBoost"):
        mlflow.xgboost.autolog()

        model = XGBClassifier(
            random_state=42,
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            eval_metric="mlogloss"
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        print("[XGBoost]")
        print("Accuracy:", acc)
        print("F1:", f1)


def main():
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Weather_Model_Comparison")

    X_train, X_test, y_train, y_test = load_data()

    train_lightgbm(X_train, X_test, y_train, y_test)
    train_random_forest(X_train, X_test, y_train, y_test)
    train_xgboost(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
