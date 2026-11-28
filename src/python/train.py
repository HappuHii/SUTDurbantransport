"""
Machine-learning benchmark for Helsinki winter cycling demand.

Input:
    resources/data/processed/
        winter_cycling_complete_dataset_interpolated_car_ownership.csv

Output folder:
    resources/data/processed/machine_learning/

Two modelling datasets are evaluated, both restricted to observations
on or before 31 December 2024:

1. WEATHER MODEL
   Predicts daily cyclist counts using weather, counter and calendar
   information.

2. SOCIOECONOMIC MODEL
   Adds local median income, local total population and local
   car-owning household share. Uses only rows with all these values.

The 2024 end date is applied to BOTH models so their analyses do not
extend into years without the complete socioeconomic data needed for
the research.

Data treatment:
   - Excludes incomplete cycling observations (is_complete=False).
   - Excludes missing cyclist counts.
   - Excludes zero cyclist counts, treated as faulty sensor observations
     according to the researcher's decision.
   - Does not replace missing observations with zero.

Train/test split:
   - Chronological 70/30 split by unique dates, not by individual rows.
   - Every counter observation for a given date stays in the same split.
   - Earlier dates train the models; later dates test them.

Algorithms:
   - Dummy median baseline
   - Poisson regression
   - Random forest regression
   - Extra trees regression
   - HistGradientBoosting regression

The script compares MAE, RMSE, R-squared, RMSLE and Poisson deviance.
It also reports performance by counter and permutation feature importance
for the best-performing algorithm in each modelling dataset.

This is a predictive analysis. Feature importance and predictions do not,
by themselves, establish causal effects of weather or winter maintenance.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_poisson_deviance,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "resources" / "data" / "processed"

INPUT_FILE = (
    PROCESSED_DIR
    / "winter_cycling_complete_dataset_interpolated_car_ownership.csv"
)

OUTPUT_DIR = PROCESSED_DIR / "machine_learning"

RANDOM_STATE = 42
TRAIN_SHARE = 0.70
PERMUTATION_REPEATS = 4
MAX_PERMUTATION_ROWS = 3000

TARGET = "cyclist_count"
DATE_COLUMN = "date"
COUNTER_COLUMN = "counter"
COMPLETENESS_COLUMN = "is_complete"

# Restrict BOTH modelling datasets to the last year for which the
# socioeconomic variables have been prepared. This includes all dates
# through 31 December 2024 and excludes 2025 onwards.
ANALYSIS_END_DATE = pd.Timestamp("2024-12-31")

# Avoid using both total precipitation and its temperature-based
# snowfall/rainfall split in the same model. The phase-specific variables
# are derived from precipitation and the temperature threshold.
WEATHER_NUMERIC_FEATURES = [
    "mean_temperature_c",
    "estimated_snowfall_mm_we",
    "estimated_rainfall_mm",
    "snow_depth_cm",
]

# User-selected socioeconomic indicators: one local median-income
# measure, total local population, and local car-owning household share.
SOCIOECONOMIC_FEATURES = [
    "local_median_income_eur",
    "local_population",
    "local_car_owning_household_share_pct",
]

CALENDAR_NUMERIC_FEATURES = ["year"]
CALENDAR_CATEGORICAL_FEATURES = ["month", "day_of_week"]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def parse_boolean_column(series: pd.Series, column_name: str) -> pd.Series:
    """Parse common boolean representations and reject unknown values."""
    if pd.api.types.is_bool_dtype(series):
        return series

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
        raise ValueError(
            f"Could not interpret some values in {column_name}: {examples}"
        )

    return mapped.astype(bool)


def make_one_hot_encoder():
    """Support both newer and older scikit-learn OneHotEncoder APIs."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def chronological_date_split(data: pd.DataFrame, train_share: float = 0.70):
    """Split by unique dates so same-day counter rows cannot cross splits."""
    unique_dates = np.array(sorted(data[DATE_COLUMN].dropna().unique()))

    if len(unique_dates) < 5:
        raise ValueError(
            f"Not enough unique dates for a chronological split: {len(unique_dates)}"
        )

    split_position = int(np.floor(len(unique_dates) * train_share))
    split_position = min(max(split_position, 1), len(unique_dates) - 1)

    cutoff_date = pd.Timestamp(unique_dates[split_position])

    train_mask = data[DATE_COLUMN] < cutoff_date
    test_mask = data[DATE_COLUMN] >= cutoff_date

    train_data = data.loc[train_mask].copy()
    test_data = data.loc[test_mask].copy()

    if train_data.empty or test_data.empty:
        raise RuntimeError("Chronological split produced an empty train or test set.")

    return train_data, test_data, cutoff_date, len(unique_dates)


def make_preprocessor(numeric_features, categorical_features):
    """Create train-fitted imputation, scaling and one-hot encoding."""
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
        # Force a dense result for estimators such as HistGradientBoosting.
        sparse_threshold=0.0,
    )


def make_models():
    """Return a small, varied set of regression algorithms."""
    return {
        "Dummy_median": DummyRegressor(strategy="median"),
        "Poisson_regression": PoissonRegressor(alpha=1.0, max_iter=1000),
        "Random_forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=3,
            max_features=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Extra_trees": ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=3,
            max_features=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_iter=250,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def calculate_metrics(y_true, y_pred):
    """Calculate regression metrics for positive count targets."""
    y_pred_nonnegative = np.clip(np.asarray(y_pred), 0, None)
    y_true_array = np.asarray(y_true)
    y_pred_positive = np.clip(y_pred_nonnegative, 1e-9, None)

    return {
        "MAE": mean_absolute_error(y_true_array, y_pred_nonnegative),
        "RMSE": np.sqrt(mean_squared_error(y_true_array, y_pred_nonnegative)),
        "R2": r2_score(y_true_array, y_pred_nonnegative),
        "RMSLE": np.sqrt(
            np.mean(
                (
                    np.log1p(y_true_array)
                    - np.log1p(y_pred_nonnegative)
                ) ** 2
            )
        ),
        "Poisson_deviance": mean_poisson_deviance(
            y_true_array,
            y_pred_positive,
        ),
    }


def make_pipeline(estimator, numeric_features, categorical_features):
    return Pipeline(
        steps=[
            (
                "preprocessor",
                make_preprocessor(numeric_features, categorical_features),
            ),
            ("model", estimator),
        ]
    )


def evaluate_dataset(
    data,
    dataset_name,
    numeric_features,
    categorical_features,
    result_rows,
    prediction_frames,
    split_rows,
    importance_rows,
    counter_metric_rows,
):
    """Fit and evaluate all algorithms for one feature set."""

    print("\n" + "=" * 68)
    print(f"MODELLING DATASET: {dataset_name}")
    print("=" * 68)

    feature_columns = numeric_features + categorical_features

    # Calendar features are generated from the observation date, so
    # check only source columns before generating year/month/weekday.
    derived_calendar_columns = {"year", "month", "day_of_week"}
    source_feature_columns = [
        column for column in feature_columns
        if column not in derived_calendar_columns
    ]
    required = [DATE_COLUMN, COUNTER_COLUMN, TARGET] + source_feature_columns

    data = data.dropna(subset=required).copy()

    # Calendar features are generated from the observation date.
    data["year"] = data[DATE_COLUMN].dt.year.astype(float)
    data["month"] = data[DATE_COLUMN].dt.month.astype(str)
    data["day_of_week"] = data[DATE_COLUMN].dt.dayofweek.astype(str)
    data[COUNTER_COLUMN] = data[COUNTER_COLUMN].astype(str)

    # Convert declared numeric features to numeric values.
    for column in numeric_features:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=numeric_features + [TARGET])

    if data.empty:
        print(f"Skipping {dataset_name}: no complete rows remain.")
        return

    train_data, test_data, cutoff_date, number_of_dates = chronological_date_split(
        data,
        TRAIN_SHARE,
    )

    X_train = train_data[feature_columns]
    X_test = test_data[feature_columns]
    y_train = train_data[TARGET].astype(float)
    y_test = test_data[TARGET].astype(float)

    if (y_train <= 0).any() or (y_test <= 0).any():
        raise ValueError(
            f"{dataset_name} contains non-positive targets after filtering."
        )

    print(f"Rows: {len(data):,}")
    print(f"Unique dates: {number_of_dates:,}")
    print(f"Train rows: {len(train_data):,}")
    print(f"Test rows: {len(test_data):,}")
    print(f"Train date range: {train_data[DATE_COLUMN].min().date()} to "
          f"{train_data[DATE_COLUMN].max().date()}")
    print(f"Test date range: {test_data[DATE_COLUMN].min().date()} to "
          f"{test_data[DATE_COLUMN].max().date()}")
    print(f"First test date (cutoff): {cutoff_date.date()}")

    split_rows.append(
        {
            "dataset": dataset_name,
            "rows_after_feature_filter": len(data),
            "unique_dates": number_of_dates,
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
        }
    )

    models = make_models()
    fitted_models = {}
    prediction_data = test_data[
        [DATE_COLUMN, COUNTER_COLUMN, TARGET]
    ].copy()

    for model_name, estimator in models.items():
        print(f"\nTraining {model_name}...")
        model_pipeline = make_pipeline(
            estimator,
            numeric_features,
            categorical_features,
        )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model_pipeline.fit(X_train, y_train)
                predictions = model_pipeline.predict(X_test)

            predictions = np.clip(predictions, 0, None)
            metrics = calculate_metrics(y_test, predictions)

            fitted_models[model_name] = model_pipeline
            prediction_data[f"pred_{model_name}"] = predictions

            result_rows.append(
                {
                    "dataset": dataset_name,
                    "model": model_name,
                    "train_rows": len(train_data),
                    "test_rows": len(test_data),
                    **metrics,
                    "status": "success",
                }
            )

            print(
                f"Test MAE={metrics['MAE']:.3f}; "
                f"RMSE={metrics['RMSE']:.3f}; "
                f"R2={metrics['R2']:.3f}; "
                f"RMSLE={metrics['RMSLE']:.3f}"
            )

        except Exception as exc:
            result_rows.append(
                {
                    "dataset": dataset_name,
                    "model": model_name,
                    "train_rows": len(train_data),
                    "test_rows": len(test_data),
                    "MAE": np.nan,
                    "RMSE": np.nan,
                    "R2": np.nan,
                    "RMSLE": np.nan,
                    "Poisson_deviance": np.nan,
                    "status": f"failed: {type(exc).__name__}: {exc}",
                }
            )
            print(f"Model failed: {type(exc).__name__}: {exc}")

    if not fitted_models:
        print(f"No models succeeded for {dataset_name}.")
        return

    # Select the lowest-MAE algorithm for descriptive per-counter
    # diagnostics and feature importance. Do not tune hyperparameters
    # against the test data based on these results.
    successful_rows = [
        row for row in result_rows
        if row["dataset"] == dataset_name
        and row["status"] == "success"
    ]
    best_row = min(successful_rows, key=lambda row: row["MAE"])
    best_model_name = best_row["model"]
    best_model = fitted_models[best_model_name]
    best_prediction_column = f"pred_{best_model_name}"

    prediction_data["best_model"] = best_model_name
    prediction_data["best_prediction"] = prediction_data[best_prediction_column]
    prediction_data["residual"] = (
        prediction_data[TARGET] - prediction_data["best_prediction"]
    )
    prediction_data["absolute_error"] = prediction_data["residual"].abs()
    prediction_data["dataset"] = dataset_name
    prediction_frames.append(prediction_data)

    print(f"\nLowest test MAE for {dataset_name}: {best_model_name}")

    # Per-counter performance for the best-performing algorithm.
    for counter, group in prediction_data.groupby(COUNTER_COLUMN):
        if len(group) < 2:
            continue

        counter_metrics = calculate_metrics(
            group[TARGET],
            group["best_prediction"],
        )

        counter_metric_rows.append(
            {
                "dataset": dataset_name,
                "best_model": best_model_name,
                "counter": counter,
                "test_observations": len(group),
                **counter_metrics,
            }
        )

    # Permutation importance is computed on a reproducible sample
    # of the test set to keep runtime manageable.
    if len(X_test) > MAX_PERMUTATION_ROWS:
        sample_index = X_test.sample(
            n=MAX_PERMUTATION_ROWS,
            random_state=RANDOM_STATE,
        ).index
        X_importance = X_test.loc[sample_index]
        y_importance = y_test.loc[sample_index]
    else:
        X_importance = X_test
        y_importance = y_test

    print("Calculating permutation feature importance...")

    try:
        importance = permutation_importance(
            best_model,
            X_importance,
            y_importance,
            scoring="neg_mean_absolute_error",
            n_repeats=PERMUTATION_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        for feature, mean_importance, std_importance in zip(
            feature_columns,
            importance.importances_mean,
            importance.importances_std,
        ):
            importance_rows.append(
                {
                    "dataset": dataset_name,
                    "best_model": best_model_name,
                    "feature": feature,
                    "permutation_importance_mean_mae_increase": mean_importance,
                    "permutation_importance_std": std_importance,
                }
            )

    except Exception as exc:
        print(
            "Permutation importance failed: "
            f"{type(exc).__name__}: {exc}"
        )


# ============================================================
# MAIN
# ============================================================

def main():
    print("\nHELSINKI WINTER CYCLING: MACHINE-LEARNING BENCHMARK")
    print("=" * 68)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        low_memory=False,
    )

    required_columns = [
        DATE_COLUMN,
        COUNTER_COLUMN,
        TARGET,
        COMPLETENESS_COLUMN,
        *WEATHER_NUMERIC_FEATURES,
    ]

    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"Required columns are missing: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    if df[DATE_COLUMN].isna().any():
        raise ValueError("Invalid or missing dates found in input data.")

    # Apply the common end date BEFORE creating either modelling dataset.
    # This prevents the weather-only model from using later dates that do
    # not have the full socioeconomic coverage required by the project.
    original_input_rows = len(df)
    after_end_date_mask = df[DATE_COLUMN] > ANALYSIS_END_DATE
    rows_after_end_date = int(after_end_date_mask.sum())
    df = df.loc[~after_end_date_mask].copy()

    if df.empty:
        raise ValueError(
            f"No observations remain on or before {ANALYSIS_END_DATE.date()}."
        )

    print(
        f"Analysis period: {df[DATE_COLUMN].min().date()} to "
        f"{df[DATE_COLUMN].max().date()}"
    )
    print(
        f"Rows after 2024 end-date filter: {len(df):,}; "
        f"rows from 2025 onwards excluded: {rows_after_end_date:,}"
    )

    df[COMPLETENESS_COLUMN] = parse_boolean_column(
        df[COMPLETENESS_COLUMN],
        COMPLETENESS_COLUMN,
    )

    # Record exclusions transparently, including overlaps.
    exclusion_rows = []

    total_rows = len(df)
    incomplete_mask = ~df[COMPLETENESS_COLUMN]
    missing_target_mask = df[TARGET].isna()
    zero_target_mask = df[TARGET].eq(0)
    negative_target_mask = df[TARGET].lt(0)

    eligible_mask = (
        df[COMPLETENESS_COLUMN]
        & df[TARGET].notna()
        & df[TARGET].gt(0)
    )

    exclusion_rows.extend(
        [
            {
                "item": "Original input rows",
                "rows": original_input_rows,
                "note": "All rows in the input dataset before the 2024 end-date filter.",
            },
            {
                "item": "Rows after 2024-12-31",
                "rows": rows_after_end_date,
                "note": "Excluded from BOTH modelling datasets so the analysis ends in 2024.",
            },
            {
                "item": "Rows within analysis period",
                "rows": total_rows,
                "note": f"Rows dated on or before {ANALYSIS_END_DATE.date()}.",
            },
            {
                "item": "Incomplete cycling observations",
                "rows": int(incomplete_mask.sum()),
                "note": "Excluded because is_complete is false.",
            },
            {
                "item": "Missing cyclist counts",
                "rows": int(missing_target_mask.sum()),
                "note": "Excluded; missing counts are not converted to zero.",
            },
            {
                "item": "Zero cyclist counts",
                "rows": int(zero_target_mask.sum()),
                "note": "Excluded as faulty sensor observations, per research decision.",
            },
            {
                "item": "Negative cyclist counts",
                "rows": int(negative_target_mask.sum()),
                "note": "Should be zero; excluded from eligible observations.",
            },
            {
                "item": "Eligible complete positive-count rows",
                "rows": int(eligible_mask.sum()),
                "note": "Rows retained before weather/socioeconomic feature availability filters.",
            },
        ]
    )

    base = df.loc[eligible_mask].copy()

    for column in WEATHER_NUMERIC_FEATURES:
        base[column] = pd.to_numeric(base[column], errors="coerce")

    # Weather model requires a complete target and the selected daily weather features.
    weather_data = base.dropna(
        subset=WEATHER_NUMERIC_FEATURES
    ).copy()

    exclusion_rows.append(
        {
            "item": "Eligible rows excluded from weather model due to missing selected weather features",
            "rows": len(base) - len(weather_data),
            "note": "Weather-model feature completeness filter.",
        }
    )

    # Weather model features: weather + counter + calendar controls.
    weather_numeric_features = (
        WEATHER_NUMERIC_FEATURES + CALENDAR_NUMERIC_FEATURES
    )
    categorical_features = (
        [COUNTER_COLUMN] + CALENDAR_CATEGORICAL_FEATURES
    )

    result_rows = []
    prediction_frames = []
    split_rows = []
    importance_rows = []
    counter_metric_rows = []

    evaluate_dataset(
        data=weather_data,
        dataset_name="Weather_only",
        numeric_features=weather_numeric_features,
        categorical_features=categorical_features,
        result_rows=result_rows,
        prediction_frames=prediction_frames,
        split_rows=split_rows,
        importance_rows=importance_rows,
        counter_metric_rows=counter_metric_rows,
    )

    # Run the extended model only if the requested socioeconomic
    # columns are present. Complete-case filtering limits the period
    # to years for which all selected socioeconomic variables exist.
    missing_socio = [
        column for column in SOCIOECONOMIC_FEATURES
        if column not in base.columns
    ]

    if missing_socio:
        print(
            "\nSkipping socioeconomic model. Missing columns: "
            f"{missing_socio}"
        )
        exclusion_rows.append(
            {
                "item": "Socioeconomic model",
                "rows": 0,
                "note": f"Skipped because columns are missing: {missing_socio}",
            }
        )
    else:
        for column in SOCIOECONOMIC_FEATURES:
            base[column] = pd.to_numeric(base[column], errors="coerce")

        socioeconomic_data = base.dropna(
            subset=WEATHER_NUMERIC_FEATURES + SOCIOECONOMIC_FEATURES
        ).copy()

        exclusion_rows.append(
            {
                "item": "Eligible rows excluded from socioeconomic model due to missing selected weather or socioeconomic features",
                "rows": len(base) - len(socioeconomic_data),
                "note": "Combined-model feature completeness filter.",
            }
        )

        socioeconomic_numeric_features = (
            WEATHER_NUMERIC_FEATURES
            + SOCIOECONOMIC_FEATURES
            + CALENDAR_NUMERIC_FEATURES
        )

        evaluate_dataset(
            data=socioeconomic_data,
            dataset_name="Weather_plus_socioeconomic",
            numeric_features=socioeconomic_numeric_features,
            categorical_features=categorical_features,
            result_rows=result_rows,
            prediction_frames=prediction_frames,
            split_rows=split_rows,
            importance_rows=importance_rows,
            counter_metric_rows=counter_metric_rows,
        )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------
    pd.DataFrame(exclusion_rows).to_csv(
        OUTPUT_DIR / "excluded_observations_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if result_rows:
        results = pd.DataFrame(result_rows).sort_values(
            ["dataset", "MAE"],
            na_position="last",
        )
        results.to_csv(
            OUTPUT_DIR / "model_comparison.csv",
            index=False,
            encoding="utf-8-sig",
        )
    else:
        results = pd.DataFrame()

    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True)
        predictions.to_csv(
            OUTPUT_DIR / "test_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if split_rows:
        pd.DataFrame(split_rows).to_csv(
            OUTPUT_DIR / "train_test_split_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if importance_rows:
        importance_df = pd.DataFrame(importance_rows).sort_values(
            ["dataset", "permutation_importance_mean_mae_increase"],
            ascending=[True, False],
        )
        importance_df.to_csv(
            OUTPUT_DIR / "permutation_feature_importance.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if counter_metric_rows:
        counter_metrics = pd.DataFrame(counter_metric_rows).sort_values(
            ["dataset", "MAE"]
        )
        counter_metrics.to_csv(
            OUTPUT_DIR / "best_model_metrics_by_counter.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # --------------------------------------------------------
    # WRITE HUMAN-READABLE SUMMARY
    # --------------------------------------------------------
    summary_lines = [
        "HELSINKI WINTER CYCLING MACHINE-LEARNING SUMMARY",
        "==================================================",
        f"Input file: {INPUT_FILE}",
        f"Original input rows: {original_input_rows:,}",
        f"Rows excluded after 2024-12-31: {rows_after_end_date:,}",
        f"Rows within analysis period: {total_rows:,}",
        f"Analysis end date applied to both models: {ANALYSIS_END_DATE.date()}",
        f"Complete positive-count rows before feature filters: {len(base):,}",
        "Zero cyclist counts excluded as faulty observations.",
        "Incomplete cycling observations excluded.",
        "Train/test split: chronological 70/30 by unique dates.",
        "All observations on the same date remain in the same split.",
        "",
        "Selected weather predictors:",
        *[f"  - {column}" for column in WEATHER_NUMERIC_FEATURES],
        "Selected socioeconomic predictors:",
        *[f"  - {column}" for column in SOCIOECONOMIC_FEATURES],
        "Calendar/counter predictors: counter, year, month, day of week.",
        "",
        "Algorithms: Dummy median, Poisson regression, Random Forest, Extra Trees, HistGradientBoosting.",
        "Metrics: MAE, RMSE, R-squared, RMSLE, Poisson deviance.",
        "",
        "Interpretation caution:",
        "Results describe predictive performance and feature importance, not causal effects.",
        "The socioeconomic model uses complete cases and therefore a shorter period.",
        "The best algorithm is identified by lowest test MAE for descriptive benchmarking; avoid further tuning on the test set.",
    ]

    if not results.empty:
        summary_lines.extend(["", "MODEL COMPARISON", "-----------------"])
        for _, row in results.iterrows():
            summary_lines.append(
                f"{row['dataset']} | {row['model']} | "
                f"MAE={row['MAE']:.3f} | RMSE={row['RMSE']:.3f} | "
                f"R2={row['R2']:.3f} | status={row['status']}"
            )

    (OUTPUT_DIR / "ml_run_summary.txt").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("MACHINE-LEARNING BENCHMARK COMPLETED")
    print("=" * 68)
    print(f"Reports saved to: {OUTPUT_DIR}")
    print(f"Both modelling datasets are restricted to dates through {ANALYSIS_END_DATE.date()}.")
    print("Review excluded_observations_summary.csv, model_comparison.csv, and train_test_split_summary.csv first.")


if __name__ == "__main__":
    main()
