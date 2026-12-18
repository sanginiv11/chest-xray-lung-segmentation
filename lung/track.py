"""Optional local MLflow import of study logs. No images or patient IDs logged."""

from pathlib import Path

import mlflow

from .report import rows


def log_study(study):
    mlflow.set_tracking_uri("sqlite:///runs/tracking.db")
    mlflow.set_experiment("Montgomery preprocessing")
    for row in rows(study / "summary.csv"):
        name = row.pop("model")
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "architecture": name.split("_")[0],
                    "preprocessing": name.split("_")[1],
                    "selected_epoch": int(row.pop("epoch")),
                }
            )
            for step in rows(study / f"{name}_history.csv"):
                mlflow.log_metrics(
                    {
                        "train_loss": float(step["loss"]),
                        "validation_dice": float(step["val_dice"]),
                    },
                    step=int(step["epoch"]),
                )
            mlflow.log_metrics(
                {key: float(value) for key, value in row.items() if value}
            )


if __name__ == "__main__":
    log_study(Path("runs/study"))
