import argparse
import inspect
import json
import os
import shutil
from contextlib import nullcontext
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = (
    BASE_DIR
    / "DataTraining_Rumah_preprocessing"
    / "DataTraining_Rumah_preprocessing.csv"
)
DEFAULT_EXPORT_DIR = BASE_DIR.parent / "artifacts" / "model"
EXPERIMENT_NAME = "Harga_Rumah_Jabodetabek_CI"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train HistGradientBoostingRegressor baseline via MLflow Project."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=str(DEFAULT_DATA_PATH),
        help="Path ke file CSV hasil preprocessing.",
    )
    parser.add_argument(
        "--export_dir",
        type=str,
        default=str(DEFAULT_EXPORT_DIR),
        help="Direktori tujuan ekspor model MLflow siap serving.",
    )
    return parser.parse_args()


def resolve_data_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        resolved = path
    elif path.exists():
        resolved = path.resolve()
    else:
        resolved = (BASE_DIR / path).resolve()

    if not resolved.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {resolved}")
    return resolved


def resolve_export_dir(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (BASE_DIR / path).resolve()


def load_data(data_path: Path):
    df = pd.read_csv(data_path)
    X = df.drop(columns=["harga_rupiah"]).astype("float64")
    y = df["harga_rupiah"].astype("float64")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    y_train_log = np.log1p(y_train)
    y_test_log = np.log1p(y_test)
    return X_train, X_test, y_train, y_test, y_train_log, y_test_log


def export_model(model, export_dir: Path, signature, input_example: pd.DataFrame) -> None:
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.parent.mkdir(parents=True, exist_ok=True)

    sig_params = inspect.signature(mlflow.sklearn.save_model).parameters
    kwargs = {
        "sk_model": model,
        "path": str(export_dir),
        "signature": signature,
        "input_example": input_example,
    }
    if "serialization_format" in sig_params:
        kwargs["serialization_format"] = mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE
    mlflow.sklearn.save_model(**kwargs)


def train_and_export(data_path: Path, export_dir: Path) -> None:
    X_train, X_test, y_train, y_test, y_train_log, y_test_log = load_data(data_path)

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(X_train, y_train_log)

    pred_train_log = model.predict(X_train)
    pred_test_log = model.predict(X_test)
    pred_test_rp = np.clip(np.expm1(pred_test_log), 0, None)

    r2_train_log = float(r2_score(y_train_log, pred_train_log))
    r2_test_log = float(r2_score(y_test_log, pred_test_log))
    mae_juta_rp = float(mean_absolute_error(y_test, pred_test_rp) / 1e6)
    rmse_juta_rp = float(root_mean_squared_error(y_test, pred_test_rp) / 1e6)

    mlflow.log_metrics(
        {
            "test_mae_juta_rp": mae_juta_rp,
            "test_rmse_juta_rp": rmse_juta_rp,
        }
    )

    signature = infer_signature(X_train, pred_train_log)
    export_model(model, export_dir, signature, X_train.head(5))

    metrics_payload = {
        "target_transform": "log1p",
        "model_type": "HistGradientBoostingRegressor",
        "data_path": str(data_path),
        "export_dir": str(export_dir),
        "n_train_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "r2_train_log": r2_train_log,
        "r2_test_log": r2_test_log,
        "test_mae_juta_rp": mae_juta_rp,
        "test_rmse_juta_rp": rmse_juta_rp,
    }
    metrics_path = export_dir.parent / "metrics_latest.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"Dataset        : {data_path}")
    print(f"Export Dir     : {export_dir}")
    print(f"Metrics JSON   : {metrics_path}")
    print(f"R2 Train (log) : {r2_train_log:.4f}")
    print(f"R2 Test (log)  : {r2_test_log:.4f}")
    print(f"MAE (Juta Rp)  : {mae_juta_rp:,.2f}")
    print(f"RMSE (Juta Rp) : {rmse_juta_rp:,.2f}")


def main() -> None:
    args = parse_args()
    data_path = resolve_data_path(args.data_path)
    export_dir = resolve_export_dir(args.export_dir)

    mlflow.autolog()

    run_id = os.getenv("MLFLOW_RUN_ID")
    if run_id:
        # Dieksekusi melalui `mlflow run`: gunakan run_id aktif tanpa menimpa URI/experiment.
        active = mlflow.active_run()
        ctx = nullcontext(active) if active and active.info.run_id == run_id else mlflow.start_run(run_id=run_id)
        with ctx:
            print(f"Tracking URI   : {mlflow.get_tracking_uri()}")
            print(f"Run ID         : {run_id}")
            train_and_export(data_path, export_dir)
    else:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or (BASE_DIR / "mlruns").as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT_NAME)
        with mlflow.start_run(run_name="ci_baseline_hgb") as run:
            print(f"Tracking URI   : {tracking_uri}")
            print(f"Run ID         : {run.info.run_id}")
            train_and_export(data_path, export_dir)


if __name__ == "__main__":
    main()
