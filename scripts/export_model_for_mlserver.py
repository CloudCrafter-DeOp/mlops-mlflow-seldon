import json
import os
from pathlib import Path

import mlflow

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_URI = os.getenv("MODEL_URI", "models:/IrisClassifier/latest")
MODEL_NAME = os.getenv("MLSERVER_MODEL_NAME", "iris-classifier")
OUTPUT_DIR = Path("/workspace/mlserver/models") / MODEL_NAME


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    local_model_path = mlflow.artifacts.download_artifacts(artifact_uri=MODEL_URI, dst_path=str(OUTPUT_DIR))

    model_settings = {
        "name": MODEL_NAME,
        "implementation": "mlserver_mlflow.MLflowRuntime",
        "parameters": {"uri": local_model_path},
    }
    (OUTPUT_DIR / "model-settings.json").write_text(
        json.dumps(model_settings, indent=2), encoding="utf-8"
    )
    print(f"Model exported for MLServer: {local_model_path}")


if __name__ == "__main__":
    main()
