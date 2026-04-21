import os
from pathlib import Path

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "IrisClassifier")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "iris-classification")


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=300, random_state=42)

    with mlflow.start_run(run_name="logreg-iris") as run:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("max_iter", 300)
        mlflow.log_metric("accuracy", acc)

        input_example = X_test.head(3)
        signature = infer_signature(X_train, model.predict(X_train))

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example,
            signature=signature,
            registered_model_name=MODEL_NAME,
        )

        features_path = Path("feature_names.txt")
        features_path.write_text("\n".join(X.columns.tolist()), encoding="utf-8")
        mlflow.log_artifact(str(features_path), artifact_path="metadata")

        run_id = run.info.run_id
        model_uri = f"runs:/{run_id}/model"
        print(f"Run ID: {run_id}")
        print(f"Model URI: {model_uri}")
        print(f"Accuracy: {acc:.4f}")

    client = MlflowClient(tracking_uri=TRACKING_URI)
    latest_versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    latest_version = max(int(v.version) for v in latest_versions)
    client.set_registered_model_alias(MODEL_NAME, "champion", latest_version)
    print(f"Registered alias: models:/{MODEL_NAME}@champion -> version {latest_version}")


if __name__ == "__main__":
    main()
