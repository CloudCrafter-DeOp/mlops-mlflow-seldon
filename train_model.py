import os
from pathlib import Path
from tempfile import TemporaryDirectory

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

        with TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            local_model_path = tmpdir_path / "model"

            mlflow.sklearn.save_model(
                sk_model=model,
                path=str(local_model_path),
                input_example=input_example,
                signature=signature,
            )
            mlflow.log_artifacts(str(local_model_path), artifact_path="model")

            features_path = tmpdir_path / "feature_names.txt"
            features_path.write_text("\n".join(X.columns.tolist()), encoding="utf-8")
            mlflow.log_artifact(str(features_path), artifact_path="metadata")

        run_id = run.info.run_id
        model_uri = f"runs:/{run_id}/model"
        print(f"Run ID: {run_id}")
        print(f"Model URI: {model_uri}")
        print(f"Model artifact URI: {mlflow.get_artifact_uri('model')}")
        print(f"Accuracy: {acc:.4f}")

    client = MlflowClient(tracking_uri=TRACKING_URI)
    registered_model = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, "champion", registered_model.version)
    print(
        f"Registered alias: models:/{MODEL_NAME}@champion -> version "
        f"{registered_model.version}"
    )


if __name__ == "__main__":
    main()
