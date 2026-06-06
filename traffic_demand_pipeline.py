import os
import sys
import warnings

try:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import RandomizedSearchCV, train_test_split
except ImportError as exc:
    missing_package = str(exc).split("'", 2)[1] if "'" in str(exc) else "required package"
    print(f"ERROR: Missing Python package: {missing_package}")
    print("Please install the required packages before running this script:")
    print("  pip install numpy pandas scikit-learn")
    sys.exit(1)

warnings.filterwarnings("ignore")


def load_data(base_path):
    train_path = os.path.join(base_path, "train.csv")
    test_path = os.path.join(base_path, "test.csv")
    sample_path = os.path.join(base_path, "sample_submission.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing training file: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Missing test file: {test_path}")
    if not os.path.exists(sample_path):
        raise FileNotFoundError(f"Missing sample submission file: {sample_path}")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    sample = pd.read_csv(sample_path)
    return train, test, sample


def safe_print_dataframe(df, name, max_rows=5):
    print(f"\n{name} shape: {df.shape}")
    print(df.head(max_rows))


def validate_columns(df, expected_columns, name):
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"{name} is missing required columns: {missing_cols}")


def eda_summary(train, test):
    print("\n===== Exploratory Data Analysis =====")
    safe_print_dataframe(train, "Train")
    safe_print_dataframe(test, "Test")

    print("\nTrain missing values:\n", train.isna().sum())
    print("\nTest missing values:\n", test.isna().sum())

    print(f"\nTrain duplicate rows: {train.duplicated().sum()}")
    print(f"Test duplicate rows: {test.duplicated().sum()}")

    print("\nTrain data types:\n", train.dtypes)
    print("\nTest data types:\n", test.dtypes)

    if "demand" in train.columns:
        print("\nTarget distribution summary:")
        print(train["demand"].describe())
        print("\nTarget skew:", train["demand"].skew())

    categorical_cols = ["geohash", "RoadType", "LargeVehicles", "Landmarks", "Weather"]
    print("\nCategorical value counts:")
    for col in categorical_cols:
        if col in train.columns:
            print(f"\n{col} (train): {train[col].fillna('missing').value_counts().head(10).to_dict()}")
        if col in test.columns:
            print(f"{col} (test): {test[col].fillna('missing').value_counts().head(10).to_dict()}")


def time_features_from_timestamp(df):
    timestamp = df["timestamp"].astype(str).fillna("0:0")
    hours = []
    minutes = []
    for value in timestamp:
        try:
            hour_str, minute_str = value.split(":")
            hours.append(int(hour_str))
            minutes.append(int(minute_str))
        except Exception:
            hours.append(0)
            minutes.append(0)
    df["hour"] = hours
    df["minute"] = minutes
    df["total_minutes"] = df["hour"] * 60 + df["minute"]

    def part_of_day(hour):
        if hour < 6:
            return "night"
        if hour < 9:
            return "early_morning"
        if hour < 12:
            return "morning"
        if hour < 16:
            return "afternoon"
        if hour < 20:
            return "evening"
        return "night"

    df["part_of_day"] = df["hour"].apply(part_of_day)
    return df


def build_feature_tables(train, test):
    # Ensure there are no target leaks during preprocessing.
    train = train.copy()
    test = test.copy()

    for col in ["geohash", "RoadType", "LargeVehicles", "Landmarks", "Weather"]:
        if col in train.columns:
            train[col] = train[col].fillna("missing").astype(str)
        if col in test.columns:
            test[col] = test[col].fillna("missing").astype(str)

    for col in ["Temperature", "NumberofLanes", "day"]:
        if col in train.columns:
            train[col] = pd.to_numeric(train[col], errors="coerce")
        if col in test.columns:
            test[col] = pd.to_numeric(test[col], errors="coerce")

    train = time_features_from_timestamp(train)
    test = time_features_from_timestamp(test)

    # Fill numeric missing values using training medians only.
    numeric_fill = {}
    for col in ["Temperature", "NumberofLanes", "day", "hour", "minute", "total_minutes"]:
        if col in train.columns:
            numeric_fill[col] = train[col].median()
            train[col] = train[col].fillna(numeric_fill[col])
        if col in test.columns:
            fill_value = numeric_fill.get(col, 0)
            test[col] = test[col].fillna(fill_value)

    # Frequency encoding for geohash and RoadType to preserve order information.
    for col in ["geohash", "RoadType"]:
        if col in train.columns:
            freq = train[col].value_counts(normalize=True)
            train[f"{col}_freq"] = train[col].map(freq).fillna(0)
            test[f"{col}_freq"] = test[col].map(freq).fillna(0)

    # Label encoding for simple categorical columns.
    categorical_map = {}
    for col in ["geohash", "RoadType", "LargeVehicles", "Landmarks", "Weather", "part_of_day"]:
        if col in train.columns:
            unique_vals = train[col].unique().tolist()
            mapping = {val: idx for idx, val in enumerate(sorted(unique_vals))}
            categorical_map[col] = mapping
            train[f"{col}_enc"] = train[col].map(mapping).fillna(-1).astype(int)
        if col in test.columns:
            mapping = categorical_map.get(col, {})
            test[f"{col}_enc"] = test[col].map(mapping).fillna(-1).astype(int)

    # Interaction features: combine day and hour, number of lanes and geohash frequency.
    if "day" in train.columns:
        train["day_hour"] = train["day"] * 100 + train["hour"]
        test["day_hour"] = test["day"] * 100 + test["hour"]
    if "NumberofLanes" in train.columns and "geohash_freq" in train.columns:
        train["lanes_geo_freq"] = train["NumberofLanes"] * train["geohash_freq"]
        test["lanes_geo_freq"] = test["NumberofLanes"] * test["geohash_freq"]

    # Create a simple numeric indicator for weather severity if possible.
    weather_order = {"Sunny": 1, "Foggy": 2, "Rainy": 3, "Snowy": 4, "missing": 0}
    if "Weather" in train.columns:
        train["weather_severity"] = train["Weather"].map(weather_order).fillna(0).astype(int)
        test["weather_severity"] = test["Weather"].map(weather_order).fillna(0).astype(int)

    return train, test


def get_feature_columns(train):
    exclude = {"Index", "timestamp", "demand", "geohash", "RoadType", "LargeVehicles", "Landmarks", "Weather", "part_of_day"}
    feature_columns = [col for col in train.columns if col not in exclude]
    return feature_columns


def evaluate_model(name, model, X_val, y_val):
    predictions = model.predict(X_val)
    r2 = r2_score(y_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    mae = mean_absolute_error(y_val, predictions)
    print(f"{name} -> R2: {r2:.5f}, RMSE: {rmse:.5f}, MAE: {mae:.5f}")
    return {"name": name, "model": model, "r2": r2, "rmse": rmse, "mae": mae}


def save_metrics(results, best_name, output_path):
    metrics = []
    for result in results:
        metrics.append(
            {
                "model": result["name"],
                "r2": result["r2"],
                "rmse": result["rmse"],
                "mae": result["mae"],
                "accuracy": np.nan,
                "selected": result["name"] == best_name,
            }
        )
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(output_path, index=False)
    return metrics_df


def tune_best_model(model, X_train, y_train):
    print("\n===== Hyperparameter Tuning for Best Model =====")
    param_distributions = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [None, 6, 8, 10, 12],
        "min_samples_split": [2, 4, 6, 8],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
    }

    if hasattr(model, "learning_rate"):
        param_distributions.update({
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "subsample": [0.6, 0.8, 1.0],
        })

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=25,
        scoring="r2",
        cv=3,
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )
    search.fit(X_train, y_train)
    print("Best tuning params:", search.best_params_)
    return search.best_estimator_


def load_external_model():
    try:
        import lightgbm as lgb

        print("Using LightGBM for extra model training.")
        return lgb.LGBMRegressor(random_state=42, n_jobs=-1)
    except ImportError:
        try:
            import xgboost as xgb

            print("Using XGBoost for extra model training.")
            return xgb.XGBRegressor(random_state=42, n_jobs=-1, objective="reg:squarederror")
        except ImportError:
            print("LightGBM and XGBoost not available; falling back to scikit-learn only.")
            return None


def main():
    base_path = os.path.join(os.path.dirname(__file__), "dataset")
    train, test, sample = load_data(base_path)

    expected_train_cols = ["Index", "geohash", "day", "timestamp", "demand", "RoadType", "NumberofLanes", "LargeVehicles", "Landmarks", "Temperature", "Weather"]
    expected_test_cols = ["Index", "geohash", "day", "timestamp", "RoadType", "NumberofLanes", "LargeVehicles", "Landmarks", "Temperature", "Weather"]
    validate_columns(train, expected_train_cols, "train.csv")
    validate_columns(test, expected_test_cols, "test.csv")

    eda_summary(train, test)

    train_fe, test_fe = build_feature_tables(train, test)
    feature_cols = get_feature_columns(train_fe)
    print("\nFinal feature columns used:", feature_cols)

    X = train_fe[feature_cols]
    y = train_fe["demand"]
    X_test = test_fe[feature_cols]

    if sample.shape[0] != X_test.shape[0]:
        print(
            f"Warning: sample submission row count ({sample.shape[0]}) does not match test row count ({X_test.shape[0]})."
        )
        print("Using test file Index values for final submission instead of sample submission.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, shuffle=True
    )

    print("\n===== Model Training and Validation =====")
    models = [
        ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
        ("ExtraTrees", ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
        ("GradientBoosting", GradientBoostingRegressor(n_estimators=200, random_state=42)),
    ]

    external_model = load_external_model()
    if external_model is not None:
        models.append((type(external_model).__name__, external_model))

    results = []
    for name, model in models:
        model.fit(X_train, y_train)
        results.append(evaluate_model(name, model, X_val, y_val))

    results.sort(key=lambda item: item["r2"], reverse=True)
    best_result = results[0]
    print("\nAll validation results sorted by R2:")
    for r in results:
        print(f"- {r['name']}: R2={r['r2']:.5f}, RMSE={r['rmse']:.5f}, MAE={r['mae']:.5f}")

    best_model = best_result["model"]
    best_name = best_result["name"]
    best_r2 = best_result["r2"]

    metrics_path = os.path.join(os.path.dirname(__file__), "metrics.csv")
    save_metrics(results, best_name, metrics_path)
    print(f"Metrics saved to: {metrics_path}")

    if best_model is not None:
        best_model = tune_best_model(best_model, X_train, y_train)
        print("\nRetraining best tuned model on full training data...")
        best_model.fit(X, y)
    else:
        raise RuntimeError("No model was available for training.")

    print("\n===== Final Prediction and Submission =====")
    submission = pd.DataFrame({"Index": test_fe["Index"].astype(int)})
    if X_test.shape[1] == 0:
        print("Test file contains only Index and no predictive features. Using average demand fallback.")
        submission["demand"] = y.mean()
    else:
        submission["demand"] = best_model.predict(X_test)

    submission = submission[["Index", "demand"]]
    submission_path = os.path.join(os.path.dirname(__file__), "submission.csv")
    submission.to_csv(submission_path, index=False)

    print("\nBest model name:", best_name)
    print(f"Validation R2 score: {best_r2:.5f}")
    print("Submission shape:", submission.shape)
    print(submission.head(5).to_string(index=False))
    print(f"\nSubmission saved to: {submission_path}")


if __name__ == "__main__":
    main()
