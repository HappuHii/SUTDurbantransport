"""
Counter-level machine-learning benchmark for Helsinki winter cycling demand.

This script follows the same modelling approach and output structure as
train_test_machine_learning.py, but fits models separately for each of the
21 cycling counters. It does not create priority scores, visualisations,
permutation-importance matrices, or extra top-feature tables.

Input:
    resources/data/processed/
        winter_cycling_complete_dataset_interpolated_car_ownership.csv

Output folder:
    resources/data/processed/counter_level_machine_learning/

Two modelling datasets are evaluated for each counter:
1. Weather_only
2. Weather_plus_socioeconomic

Both are restricted to observations through 31 December 2024.

Data treatment:
- Excludes incomplete cycling observations (is_complete=False).
- Excludes missing cyclist counts.
- Excludes zero cyclist counts, treated as faulty observations by the
  researcher.
- Does not replace missing observations with zero.
- Uses complete cases for the features required by each model.

Train/test split:
- Chronological 70/30 split by unique dates within each counter and dataset.
- Earlier dates train; later dates test.

Fixed algorithms for consistent comparisons across counters:
- Weather_only: Histogram Gradient Boosting regression.
- Weather_plus_socioeconomic: Extra Trees regression.

The same algorithm and hyperparameters are used for every counter within
each modelling dataset. No per-counter algorithm selection is performed.
Permutation feature importance is calculated for the specified algorithm
on that counter's held-out test data.

Important interpretation:
Permutation importance measures predictive reliance, not whether a factor
increases or decreases cycling and not causal effects. The counter variable
is not included as a predictor because each model is fitted to one counter;
location is held constant within each individual model.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_poisson_deviance,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================================
# PATHS AND SETTINGS
# ============================================================================

# Store this script directly in src/python/.
ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "resources" / "data" / "processed"

INPUT_FILE = (
    PROCESSED_DIR
    / "winter_cycling_complete_dataset_interpolated_car_ownership.csv"
)
OUTPUT_DIR = PROCESSED_DIR / "counter_level_machine_learning"

TARGET = "cyclist_count"
DATE_COLUMN = "date"
COUNTER_COLUMN = "counter"
COMPLETENESS_COLUMN = "is_complete"
ANALYSIS_END_DATE = pd.Timestamp("2024-12-31")

TRAIN_SHARE = 0.70
RANDOM_STATE = 42
PERMUTATION_REPEATS = 4
MAX_PERMUTATION_ROWS = 3000
MIN_TRAIN_ROWS = 100
MIN_TEST_ROWS = 30

WEATHER_NUMERIC_FEATURES = [
    "mean_temperature_c",
    "estimated_snowfall_mm_we",
    "estimated_rainfall_mm",
    "snow_depth_cm",
    "year",
]
WEATHER_CATEGORICAL_FEATURES = ["month", "day_of_week"]
SOCIOECONOMIC_FEATURES = [
    "local_median_income_eur",
    "local_population",
    "local_car_owning_household_share_pct",
]

DATASET_CONFIGS = {
    "Weather_only": {
        "numeric_features": WEATHER_NUMERIC_FEATURES,
        "categorical_features": WEATHER_CATEGORICAL_FEATURES,
    },
    "Weather_plus_socioeconomic": {
        "numeric_features": WEATHER_NUMERIC_FEATURES + SOCIOECONOMIC_FEATURES,
        "categorical_features": WEATHER_CATEGORICAL_FEATURES,
    },
}


# ============================================================================
# HELPERS
# ============================================================================

def parse_boolean_column(series: pd.Series, column_name: str) -> pd.Series:
    """Parse common Boolean representations and reject unknown values."""
    if pd.api.types.is_bool_dtype(series):
        if series.isna().any():
            raise ValueError(f"{column_name} contains missing Boolean values.")
        return series.astype(bool)

    mapped = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
                "1": True,
                "0": False,
                "yes": True,
                "no": False,
            }
        )
    )
    if mapped.isna().any():
        examples = series[mapped.isna()].drop_duplicates().head(10).tolist()
        raise ValueError(f"Cannot interpret {column_name} values: {examples}")
    return mapped.astype(bool)


def make_one_hot_encoder():
    """Support both recent and older scikit-learn OneHotEncoder APIs."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_preprocessor(numeric_features, categorical_features):
    """Build imputers, scaling and one-hot encoding; fit only on training data."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def make_fixed_model(dataset_name: str):
    """Return the pre-specified algorithm for each modelling dataset."""
    if dataset_name == "Weather_only":
        return "Hist_gradient_boosting", HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_iter=250,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )

    if dataset_name == "Weather_plus_socioeconomic":
        return "Extra_trees", ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=3,
            max_features=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )

    raise ValueError(f"Unknown modelling dataset: {dataset_name}")


def make_pipeline(estimator, numeric_features, categorical_features):
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(numeric_features, categorical_features)),
            ("model", estimator),
        ]
    )


def chronological_date_split(data: pd.DataFrame):
    """Split by unique dates within one counter; dates cannot cross the split."""
    unique_dates = np.array(sorted(data[DATE_COLUMN].dropna().unique()))
    if len(unique_dates) < 5:
        raise ValueError(
            f"Not enough unique dates for a chronological split: {len(unique_dates)}"
        )

    split_position = int(np.floor(len(unique_dates) * TRAIN_SHARE))
    split_position = min(max(split_position, 1), len(unique_dates) - 1)
    cutoff_date = pd.Timestamp(unique_dates[split_position])

    train_data = data.loc[data[DATE_COLUMN] < cutoff_date].copy()
    test_data = data.loc[data[DATE_COLUMN] >= cutoff_date].copy()
    if train_data.empty or test_data.empty:
        raise RuntimeError("Chronological split produced an empty partition.")
    return train_data, test_data, cutoff_date, len(unique_dates)


def calculate_metrics(y_true, y_pred):
    """Calculate the same metrics as the project-wide ML benchmark."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    y_pred_positive = np.clip(y_pred, 1e-9, None)

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
        "RMSLE": float(
            np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))
        ),
        "Poisson_deviance": float(
            mean_poisson_deviance(y_true, y_pred_positive)
        ),
    }


def get_feature_group(feature: str) -> str:
    if feature in {"year", "month", "day_of_week"}:
        return "calendar"
    if feature in SOCIOECONOMIC_FEATURES:
        return "socioeconomic"
    return "weather"


def prepare_counter_dataset(
    counter_data: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Generate calendar predictors and coerce numeric features."""
    out = counter_data.copy()
    out["year"] = out[DATE_COLUMN].dt.year.astype(float)
    out["month"] = out[DATE_COLUMN].dt.month.astype(str)
    out["day_of_week"] = out[DATE_COLUMN].dt.dayofweek.astype(str)

    for column in numeric_features:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def append_exclusion(exclusion_rows, step, rows, detail):
    exclusion_rows.append({"step": step, "rows": int(rows), "detail": detail})


# ============================================================================
# MODEL ONE COUNTER × DATASET
# ============================================================================

def evaluate_counter_dataset(
    counter_data,
    counter_name,
    dataset_name,
    numeric_features,
    categorical_features,
    model_comparison_rows,
    prediction_frames,
    split_rows,
    importance_rows,
    best_counter_rows,
):
    """Fit the dataset's pre-specified algorithm for one counter."""
    features = numeric_features + categorical_features
    prepared = prepare_counter_dataset(
        counter_data, numeric_features, categorical_features
    )

    before_feature_filter = len(prepared)
    model_data = prepared.dropna(subset=[TARGET, DATE_COLUMN] + features).copy()
    after_feature_filter = len(model_data)

    algorithm_name, estimator = make_fixed_model(dataset_name)

    if model_data.empty:
        model_comparison_rows.append({
            "dataset": dataset_name,
            "counter": counter_name,
            "model": algorithm_name,
            "status": "skipped: no complete feature rows",
        })
        return

    model_data = model_data.sort_values(DATE_COLUMN).reset_index(drop=True)
    duplicate_dates = model_data[DATE_COLUMN].duplicated().sum()
    if duplicate_dates:
        raise ValueError(
            f"{counter_name} has {duplicate_dates} duplicate dates in {dataset_name}."
        )

    train_data, test_data, cutoff_date, n_dates = chronological_date_split(model_data)

    split_rows.append({
        "dataset": dataset_name,
        "counter": counter_name,
        "algorithm": algorithm_name,
        "rows_before_feature_filter": before_feature_filter,
        "rows_after_feature_filter": after_feature_filter,
        "rows_removed_for_missing_features": before_feature_filter - after_feature_filter,
        "unique_dates": n_dates,
        "train_rows": len(train_data),
        "test_rows": len(test_data),
        "train_dates": train_data[DATE_COLUMN].nunique(),
        "test_dates": test_data[DATE_COLUMN].nunique(),
        "train_start": train_data[DATE_COLUMN].min(),
        "train_end": train_data[DATE_COLUMN].max(),
        "test_start": test_data[DATE_COLUMN].min(),
        "test_end": test_data[DATE_COLUMN].max(),
        "cutoff_date": cutoff_date,
        "train_share_by_date": TRAIN_SHARE,
    })

    if len(train_data) < MIN_TRAIN_ROWS or len(test_data) < MIN_TEST_ROWS:
        status = (
            f"skipped: insufficient sample (train={len(train_data)}, "
            f"test={len(test_data)})"
        )
        model_comparison_rows.append({
            "dataset": dataset_name,
            "counter": counter_name,
            "model": algorithm_name,
            "train_rows": len(train_data),
            "test_rows": len(test_data),
            "status": status,
        })
        print(f"  SKIPPED {counter_name} | {dataset_name}: {status}")
        return

    X_train = train_data[features]
    X_test = test_data[features]
    y_train = train_data[TARGET].astype(float)
    y_test = test_data[TARGET].astype(float)

    if (y_train <= 0).any() or (y_test <= 0).any():
        raise ValueError("Non-positive target found after filtering.")

    pipeline = make_pipeline(estimator, numeric_features, categorical_features)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X_train, y_train)
            predictions = np.clip(pipeline.predict(X_test), 0, None)

        metrics = calculate_metrics(y_test, predictions)
        model_comparison_rows.append({
            "dataset": dataset_name,
            "counter": counter_name,
            "model": algorithm_name,
            "train_rows": len(train_data),
            "test_rows": len(test_data),
            **metrics,
            "status": "success",
        })

    except Exception as exc:
        model_comparison_rows.append({
            "dataset": dataset_name,
            "counter": counter_name,
            "model": algorithm_name,
            "train_rows": len(train_data),
            "test_rows": len(test_data),
            "MAE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
            "RMSLE": np.nan,
            "Poisson_deviance": np.nan,
            "status": f"failed: {type(exc).__name__}: {exc}",
        })
        print(f"  FAILED {counter_name} | {dataset_name} | {algorithm_name}: {exc}")
        return

    best_counter_rows.append({
        "dataset": dataset_name,
        "counter": counter_name,
        "best_model": algorithm_name,
        "model_selection_method": "pre-specified common algorithm for dataset",
        "train_rows": len(train_data),
        "test_rows": len(test_data),
        "train_start": train_data[DATE_COLUMN].min(),
        "train_end": train_data[DATE_COLUMN].max(),
        "test_start": test_data[DATE_COLUMN].min(),
        "test_end": test_data[DATE_COLUMN].max(),
        **metrics,
    })

    # Keep test predictions in the same long-format structure as the
    # project-wide benchmark. There is one pre-specified algorithm per
    # counter and modelling dataset.
    residuals = y_test.to_numpy() - predictions
    prediction_frames.append(pd.DataFrame({
        "dataset": dataset_name,
        "counter": counter_name,
        "date": test_data[DATE_COLUMN].to_numpy(),
        "actual_cyclist_count": y_test.to_numpy(),
        "model": algorithm_name,
        "predicted_cyclist_count": predictions,
        "residual": residuals,
        "absolute_error": np.abs(residuals),
        "is_best_model": True,
    }))

    # Permutation importance is calculated on held-out test data, using
    # the original predictors so categorical features are permuted as a whole.
    if len(X_test) > MAX_PERMUTATION_ROWS:
        sample_index = X_test.sample(
            n=MAX_PERMUTATION_ROWS, random_state=RANDOM_STATE
        ).index
        X_importance = X_test.loc[sample_index]
        y_importance = y_test.loc[sample_index]
    else:
        X_importance = X_test
        y_importance = y_test

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            importance = permutation_importance(
                pipeline,
                X_importance,
                y_importance,
                scoring="neg_mean_absolute_error",
                n_repeats=PERMUTATION_REPEATS,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )

        for feature, mean_value, std_value in zip(
            features,
            importance.importances_mean,
            importance.importances_std,
        ):
            importance_rows.append({
                "dataset": dataset_name,
                "counter": counter_name,
                "best_model": algorithm_name,
                "feature": feature,
                "feature_group": get_feature_group(feature),
                "permutation_importance_mean_mae_increase": float(mean_value),
                "permutation_importance_std": float(std_value),
                "test_observations": len(X_importance),
                "test_start": test_data[DATE_COLUMN].min(),
                "test_end": test_data[DATE_COLUMN].max(),
            })
    except Exception as exc:
        print(
            f"  WARNING: permutation importance failed for {counter_name} "
            f"| {dataset_name}: {type(exc).__name__}: {exc}"
        )

    print(
        f"  {counter_name} | {dataset_name} | {algorithm_name}: "
        f"MAE={metrics['MAE']:.2f}; RMSE={metrics['RMSE']:.2f}; "
        f"R2={metrics['R2']:.3f}"
    )


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    print("\nHELSINKI WINTER CYCLING: COUNTER-LEVEL MACHINE-LEARNING BENCHMARK")
    print("=" * 76)
    print("Fixed algorithms are used consistently across all counters:")
    print("  Weather_only: Histogram Gradient Boosting")
    print("  Weather_plus_socioeconomic: Extra Trees")
    print("No per-counter algorithm selection, composite score, visualisations or matrices.")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}\n"
            "Check that the final processed dataset exists."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", low_memory=False)

    required_columns = [
        DATE_COLUMN,
        COUNTER_COLUMN,
        TARGET,
        COMPLETENESS_COLUMN,
        "mean_temperature_c",
        "estimated_snowfall_mm_we",
        "estimated_rainfall_mm",
        "snow_depth_cm",
        *SOCIOECONOMIC_FEATURES,
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    if df[DATE_COLUMN].isna().any():
        raise ValueError("Date column contains missing or invalid dates.")

    original_rows = len(df)
    exclusion_rows = []

    # Apply the same common period restriction as the project-wide script.
    within_period = df.loc[df[DATE_COLUMN] <= ANALYSIS_END_DATE].copy()
    append_exclusion(
        exclusion_rows,
        "Input rows",
        original_rows,
        "All rows in the interpolated/backcast/extrapolated master dataset.",
    )
    append_exclusion(
        exclusion_rows,
        "Rows within analysis period through 2024-12-31",
        len(within_period),
        f"Dates on or before {ANALYSIS_END_DATE.date()}.",
    )
    append_exclusion(
        exclusion_rows,
        "Rows excluded after 2024-12-31",
        original_rows - len(within_period),
        "Dates after the selected analysis end date.",
    )

    within_period[COMPLETENESS_COLUMN] = parse_boolean_column(
        within_period[COMPLETENESS_COLUMN], COMPLETENESS_COLUMN
    )

    # Sequential, mutually exclusive exclusion counts.
    current = within_period
    complete = current.loc[current[COMPLETENESS_COLUMN]].copy()
    append_exclusion(
        exclusion_rows,
        "Rows excluded as incomplete cycling observations",
        len(current) - len(complete),
        "is_complete=False.",
    )

    count_present = complete.loc[complete[TARGET].notna()].copy()
    append_exclusion(
        exclusion_rows,
        "Rows excluded for missing cyclist count",
        len(complete) - len(count_present),
        "Missing cyclist_count after incomplete observations were removed.",
    )

    positive = count_present.loc[count_present[TARGET] > 0].copy()
    append_exclusion(
        exclusion_rows,
        "Rows excluded for zero or negative cyclist count",
        len(count_present) - len(positive),
        "Zero counts are treated as faulty sensor observations; negative counts are also excluded.",
    )

    valid = positive.copy()
    valid[COUNTER_COLUMN] = valid[COUNTER_COLUMN].astype(str)

    numeric_source_features = [
        "mean_temperature_c",
        "estimated_snowfall_mm_we",
        "estimated_rainfall_mm",
        "snow_depth_cm",
        *SOCIOECONOMIC_FEATURES,
    ]
    for column in numeric_source_features:
        valid[column] = pd.to_numeric(valid[column], errors="coerce")

    print(f"Original input rows: {original_rows:,}")
    print(f"Rows through 2024-12-31: {len(within_period):,}")
    print(f"Rows after common cycling filters: {len(valid):,}")
    print(f"Counters: {valid[COUNTER_COLUMN].nunique():,}")
    print(f"Analysis end date: {ANALYSIS_END_DATE.date()}")
    print("Split: chronological 70/30 by unique dates within each counter and dataset")

    model_comparison_rows = []
    prediction_frames = []
    split_rows = []
    importance_rows = []
    best_counter_rows = []

    counters = sorted(valid[COUNTER_COLUMN].dropna().unique())
    if not counters:
        raise ValueError("No counters remain after the cycling quality filters.")

    for counter_name in counters:
        counter_data = valid.loc[valid[COUNTER_COLUMN] == counter_name].copy()
        print(f"\nCounter: {counter_name} ({len(counter_data):,} eligible rows)")

        for dataset_name, config in DATASET_CONFIGS.items():
            evaluate_counter_dataset(
                counter_data=counter_data,
                counter_name=counter_name,
                dataset_name=dataset_name,
                numeric_features=config["numeric_features"],
                categorical_features=config["categorical_features"],
                model_comparison_rows=model_comparison_rows,
                prediction_frames=prediction_frames,
                split_rows=split_rows,
                importance_rows=importance_rows,
                best_counter_rows=best_counter_rows,
            )

    # ------------------------------------------------------------------------
    # SAVE THE SAME CORE OUTPUT SET AS THE PROJECT-WIDE ML SCRIPT
    # ------------------------------------------------------------------------
    pd.DataFrame(exclusion_rows).to_csv(
        OUTPUT_DIR / "excluded_observations_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    comparison = pd.DataFrame(model_comparison_rows)
    # Keep the same predictable comparison columns even if a counter/dataset
    # was skipped before metrics could be calculated.
    for column in [
        "dataset", "counter", "model", "train_rows", "test_rows",
        "MAE", "RMSE", "R2", "RMSLE", "Poisson_deviance", "status",
    ]:
        if column not in comparison.columns:
            comparison[column] = pd.Series(dtype="object")
    comparison = comparison.sort_values(
        ["dataset", "counter", "MAE"], na_position="last"
    )
    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_csv(
            OUTPUT_DIR / "test_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

    pd.DataFrame(split_rows).to_csv(
        OUTPUT_DIR / "train_test_split_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    importance_df = pd.DataFrame(importance_rows)
    if not importance_df.empty:
        importance_df = importance_df.sort_values(
            ["dataset", "counter", "permutation_importance_mean_mae_increase"],
            ascending=[True, True, False],
        )
    importance_df.to_csv(
        OUTPUT_DIR / "permutation_feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_metrics_df = pd.DataFrame(best_counter_rows)
    if not best_metrics_df.empty:
        best_metrics_df = best_metrics_df.sort_values(
            ["dataset", "counter"]
        )
    best_metrics_df.to_csv(
        OUTPUT_DIR / "best_model_metrics_by_counter.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ------------------------------------------------------------------------
    # HUMAN-READABLE RUN SUMMARY
    # ------------------------------------------------------------------------
    summary_lines = [
        "HELSINKI WINTER CYCLING: COUNTER-LEVEL MACHINE-LEARNING SUMMARY",
        "=" * 70,
        f"Input file: {INPUT_FILE}",
        f"Original input rows: {original_rows:,}",
        f"Analysis end date: {ANALYSIS_END_DATE.date()}",
        f"Rows after common cycling filters: {len(valid):,}",
        f"Counters analysed: {len(counters)}",
        "Train/test split: chronological 70/30 by unique dates within each counter and dataset.",
        "Fixed algorithms are used consistently across all 21 counters:",
        "  Weather_only: Histogram Gradient Boosting.",
        "  Weather_plus_socioeconomic: Extra Trees.",
        "No per-counter algorithm selection is performed.",
        "Permutation feature importance: calculated for the specified algorithm on that counter's held-out test data.",
        "",
        "Modelling datasets:",
        "  Weather_only: weather + year/month/day-of-week predictors.",
        "  Weather_plus_socioeconomic: same predictors plus local income, population and car ownership.",
        "",
        "Exclusions:",
        "  - Incomplete cycling observations (is_complete=False).",
        "  - Missing cyclist_count.",
        "  - Zero cyclist_count (treated as faulty sensor observations per researcher decision).",
        "  - Dates after 2024-12-31.",
        "  - Rows missing features required by the relevant model.",
        "",
        "Interpretation:",
        "  Permutation importance is the increase in held-out MAE after shuffling a feature.",
        "  It indicates predictive contribution, not direction of association or causality.",
        "  The same algorithm within each dataset makes counter-level comparisons more consistent.",
        "  Correlated predictors can share or mask importance.",
        "  No composite maintenance-priority score or importance matrix is produced.",
        "",
        "Outputs (same core files as the project-wide machine-learning script):",
        "  excluded_observations_summary.csv",
        "  model_comparison.csv",
        "  test_predictions.csv",
        "  train_test_split_summary.csv",
        "  permutation_feature_importance.csv",
        "  best_model_metrics_by_counter.csv",
        "  ml_run_summary.txt",
    ]

    successful = (
        (comparison["status"] == "success").sum()
        if not comparison.empty and "status" in comparison
        else 0
    )
    summary_lines.extend([
        "",
        f"Model fits successfully completed: {successful}",
        f"Fixed-algorithm counter/dataset results: {len(best_counter_rows)}",
        f"Permutation-importance rows: {len(importance_df)}",
    ])
    (OUTPUT_DIR / "ml_run_summary.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    print("\n" + "=" * 76)
    print("COUNTER-LEVEL MACHINE-LEARNING ANALYSIS COMPLETED")
    print("=" * 76)
    print(f"Successful fixed-algorithm fits: {successful}")
    print(f"Fixed-algorithm counter/dataset results: {len(best_counter_rows)}")
    print(f"Permutation importance rows: {len(importance_df):,}")
    print(f"Output folder: {OUTPUT_DIR}")



if __name__ == "__main__":
    main()
