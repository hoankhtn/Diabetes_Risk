import pandas as pd


def add_derived_features(data: pd.DataFrame) -> pd.DataFrame:
    required_columns = {"blood_pressure_systolic", "blood_pressure_diastolic"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    result = data.copy()
    result["pulse_pressure"] = (
        result["blood_pressure_systolic"] - result["blood_pressure_diastolic"]
    )
    return result


def add_time_features(data: pd.DataFrame, date_column: str) -> pd.DataFrame:
    if date_column not in data.columns:
        raise ValueError(f"Missing date column: {date_column!r}")

    result = data.copy()
    dates = pd.to_datetime(result[date_column], errors="raise")
    result[f"{date_column}_year"] = dates.dt.year
    result[f"{date_column}_month"] = dates.dt.month
    result[f"{date_column}_day"] = dates.dt.day
    result[f"{date_column}_day_of_week"] = dates.dt.dayofweek
    return result
