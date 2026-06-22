"""
cost_overrun_pipeline.py
========================
Enterprise-grade construction cost overrun prediction pipeline.

Uses Earned Value Management (EVM) feature engineering and a
Random Forest regressor wrapped in a scikit-learn Pipeline to
predict cost overruns on future project line items.

Usage
-----
    python cost_overrun_pipeline.py

Environment variables (all optional — falls back to defaults):
    HISTORICAL_DATA_PATH   Path to the Excel file used for training.
                           Default: data/Costoverrun.xlsx
    FUTURE_DATA_PATH       Path to the Excel file used for inference.
                           Default: data/Costoverrun.xlsx
    EXPORT_OUTPUT_PATH     Destination CSV for forecast results.
                           Default: outputs/future_forecast_outputs.csv

Author : Pratiksha Vyas
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — override via environment variables for CI/CD portability
# ---------------------------------------------------------------------------
_BASE_DIR = Path(__file__).resolve().parent

HISTORICAL_DATA_PATH: Path = Path(
    os.environ.get("HISTORICAL_DATA_PATH", _BASE_DIR / "data" / "Costoverrun.xlsx")
)
FUTURE_DATA_PATH: Path = Path(
    os.environ.get("FUTURE_DATA_PATH", _BASE_DIR / "data" / "Costoverrun.xlsx")
)
EXPORT_OUTPUT_PATH: Path = Path(
    os.environ.get("EXPORT_OUTPUT_PATH", _BASE_DIR / "outputs" / "future_forecast_outputs.csv")
)

# Schema definitions — single source of truth for column names
CATEGORICAL_FEATURES: list[str] = ["CostFamilyL2Description"]
NUMERICAL_FEATURES: list[str] = [
    "revisedQuantity",
    "RevisedRate",
    "workDoneQuantity",
    "ActualRate",
    "Quantity_Completion_Pct",
    "Planned_Budget_Value",
]
FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COLUMN: str = "Cost_Overrun_Value"
DATE_COLUMN: str = "documentDate"

# Cross-validation folds for pipeline evaluation
CV_FOLDS: int = 5


# ---------------------------------------------------------------------------
# 1. Data Loading & Validation
# ---------------------------------------------------------------------------

def load_and_validate_data(file_path: Path) -> pd.DataFrame:
    """
    Load an Excel workbook and perform defensive schema validation.

    Parameters
    ----------
    file_path : Path
        Absolute or relative path to the source ``.xlsx`` file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with ``documentDate`` parsed as ``datetime64``
        and rows missing the EVM anchor columns dropped.

    Raises
    ------
    FileNotFoundError
        If ``file_path`` does not exist on disk.
    KeyError
        If mandatory columns are absent from the workbook schema.
    """
    try:
        logger.info("Reading data from: %s", file_path)
        df = pd.read_excel(file_path)
    except FileNotFoundError as exc:
        logger.error(
            "Source file not found at '%s'. "
            "Set the correct path via the HISTORICAL_DATA_PATH / "
            "FUTURE_DATA_PATH environment variables.",
            file_path,
        )
        raise FileNotFoundError(f"Data file not found: {file_path}") from exc
    except Exception as exc:
        logger.error("Unexpected error while reading '%s': %s", file_path, exc)
        raise

    # --- Schema guard ---
    required_raw_columns = {
        DATE_COLUMN,
        "revisedQuantity",
        "RevisedRate",
        "workDoneQuantity",
        "ActualRate",
        "ACWP",
        "CostFamilyL2Description",
    }
    missing = required_raw_columns - set(df.columns)
    if missing:
        raise KeyError(
            f"Source file is missing required column(s): {sorted(missing)}. "
            "Verify the workbook schema matches the expected contract."
        )

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    logger.info("Loaded %d rows × %d columns.", *df.shape)
    return df


# ---------------------------------------------------------------------------
# 2. EVM Feature Engineering
# ---------------------------------------------------------------------------

def engineer_evm_features(df: pd.DataFrame, *, drop_null_target: bool = True) -> pd.DataFrame:
    """
    Apply Earned Value Management (EVM) transformations to produce
    model-ready features and the regression target.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe returned by :func:`load_and_validate_data`.
    drop_null_target : bool, optional
        When ``True`` (default), rows where the derived target column
        ``Cost_Overrun_Value`` is NaN are removed.  Set to ``False``
        during inference so no rows are silently discarded.

    Returns
    -------
    pd.DataFrame
        Input dataframe augmented with derived EVM columns:

        - ``Planned_Budget_Value`` — budgeted cost of work scheduled
        - ``Earned_Value``         — budgeted cost of work performed
        - ``Cost_Overrun_Value``   — actual minus earned (training target)
        - ``Quantity_Completion_Pct`` — physical progress percentage
    """
    df = df.copy()

    df["Planned_Budget_Value"] = df["revisedQuantity"] * df["RevisedRate"]
    df["Earned_Value"] = df["workDoneQuantity"] * df["RevisedRate"]
    df["Cost_Overrun_Value"] = df["ACWP"] - df["Earned_Value"]
    df["Quantity_Completion_Pct"] = (
        df["workDoneQuantity"] / (df["revisedQuantity"] + 1e-9)
    ) * 100

    # Fill numeric inference gaps without distorting covariance boundaries
    df["Quantity_Completion_Pct"] = df["Quantity_Completion_Pct"].fillna(0.0)
    df["Planned_Budget_Value"] = df["Planned_Budget_Value"].fillna(0.0)

    if drop_null_target:
        pre_drop = len(df)
        df = df.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
        dropped = pre_drop - len(df)
        if dropped:
            logger.warning(
                "Dropped %d row(s) with null '%s' values.", dropped, TARGET_COLUMN
            )

    logger.info("EVM feature engineering complete — %d rows retained.", len(df))
    return df


# ---------------------------------------------------------------------------
# 3. Pipeline Construction & Training
# ---------------------------------------------------------------------------

def _build_preprocessor() -> ColumnTransformer:
    """
    Construct the feature preprocessing transformer.

    Categorical features are one-hot encoded (unknown categories at
    inference time are silently ignored).  Numerical features are
    z-score standardised.  Both transformers live inside the Pipeline,
    ensuring zero data leakage between fit and transform phases.

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessing transformer.
    """
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            (
                "num",
                StandardScaler(),
                NUMERICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def train_production_pipeline(df: pd.DataFrame) -> Pipeline:
    """
    Fit a production scikit-learn Pipeline on labelled historical data.

    The pipeline chains preprocessing (OHE + StandardScaler) with a
    Random Forest regressor.  Cross-validated R² scores are logged for
    monitoring.

    Parameters
    ----------
    df : pd.DataFrame
        EVM-engineered dataframe containing both ``FEATURE_COLUMNS``
        and ``TARGET_COLUMN``.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Fitted production pipeline ready for inference.

    Raises
    ------
    ValueError
        If the training matrix is empty after feature selection.
    """
    X_train = df[FEATURE_COLUMNS]
    y_train = df[TARGET_COLUMN]

    if X_train.empty:
        raise ValueError(
            "Training matrix is empty. "
            "Ensure the historical data file contains valid rows."
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", _build_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=None,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    logger.info(
        "Running %d-fold cross-validation on %d training samples …",
        CV_FOLDS,
        len(X_train),
    )
    cv_scores: np.ndarray = cross_val_score(
        pipeline, X_train, y_train, cv=CV_FOLDS, scoring="r2", n_jobs=-1
    )
    logger.info(
        "CV R² scores: %s  →  mean=%.4f  std=%.4f",
        np.round(cv_scores, 4),
        cv_scores.mean(),
        cv_scores.std(),
    )

    logger.info("Fitting final pipeline on full training corpus …")
    pipeline.fit(X_train, y_train)
    logger.info("Pipeline training complete.")
    return pipeline


# ---------------------------------------------------------------------------
# 4. Inference & Export
# ---------------------------------------------------------------------------

def generate_forward_forecast(
    pipeline: Pipeline,
    df_future: pd.DataFrame,
    export_path: Path,
) -> pd.DataFrame:
    """
    Score unseen project line items and persist the forecast to disk.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        A fully fitted production pipeline returned by
        :func:`train_production_pipeline`.
    df_future : pd.DataFrame
        EVM-engineered inference dataframe (``drop_null_target=False``).
    export_path : Path
        Destination path for the forecast CSV.  Parent directories are
        created automatically if absent.

    Returns
    -------
    pd.DataFrame
        ``df_future`` with an appended ``Future_Predicted_Overrun``
        column (rounded to 2 decimal places).

    Raises
    ------
    OSError
        If the export directory cannot be created or the file cannot
        be written (e.g. permission error).
    """
    logger.info("Scoring %d future rows …", len(df_future))
    X_future = df_future[FEATURE_COLUMNS]
    df_future = df_future.copy()
    df_future["Future_Predicted_Overrun"] = pipeline.predict(X_future)

    # Round all float columns for clean downstream consumption
    float_cols = df_future.select_dtypes(include=["float64"]).columns
    df_future[float_cols] = df_future[float_cols].round(2)

    try:
        export_path.parent.mkdir(parents=True, exist_ok=True)
        df_future.to_csv(export_path, index=False)
        logger.info("Forecast exported to: %s", export_path)
    except OSError as exc:
        logger.error("Failed to write forecast to '%s': %s", export_path, exc)
        raise

    return df_future


# ---------------------------------------------------------------------------
# 5. Orchestration Entry Point
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    """
    End-to-end orchestrator — trains the model on historical data and
    scores the future horizon, then exports results.

    This function is the sole entry point called by ``__main__``.
    All sub-steps surface meaningful errors via logging before
    re-raising so CI/CD pipelines receive a non-zero exit code on
    failure.
    """
    logger.info("=" * 70)
    logger.info("  COST OVERRUN PREDICTION PIPELINE — STARTING")
    logger.info("=" * 70)

    # -- Stage 1: Historical data ----------------------------------------
    logger.info("[1/4] Loading historical training data …")
    df_raw_hist = load_and_validate_data(HISTORICAL_DATA_PATH)

    logger.info("[2/4] Engineering EVM features for training corpus …")
    df_hist = engineer_evm_features(df_raw_hist, drop_null_target=True)

    # -- Stage 2: Model training -----------------------------------------
    logger.info("[3/4] Training production pipeline …")
    production_pipeline = train_production_pipeline(df_hist)

    # -- Stage 3: Future inference ---------------------------------------
    logger.info("[4/4] Generating forward forecast …")
    df_raw_future = load_and_validate_data(FUTURE_DATA_PATH)
    df_future = engineer_evm_features(df_raw_future, drop_null_target=False)
    df_forecast = generate_forward_forecast(
        production_pipeline, df_future, EXPORT_OUTPUT_PATH
    )

    # -- Summary ---------------------------------------------------------
    logger.info("=" * 70)
    logger.info("  PIPELINE COMPLETE")
    logger.info("  Rows scored        : %d", len(df_forecast))
    logger.info(
        "  Predicted overrun  : min=%.2f  max=%.2f  mean=%.2f",
        df_forecast["Future_Predicted_Overrun"].min(),
        df_forecast["Future_Predicted_Overrun"].max(),
        df_forecast["Future_Predicted_Overrun"].mean(),
    )
    logger.info("  Output path        : %s", EXPORT_OUTPUT_PATH)
    logger.info("=" * 70)


if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:  # noqa: BLE001
        logger.critical("Pipeline failed with unrecoverable error: %s", exc, exc_info=True)
        sys.exit(1)
