"""
Profiles a raw DataFrame: infers semantic column types (beyond pandas dtype),
flags missingness, outliers, high-cardinality categoricals, likely identifier
columns, and constant columns. This profile feeds both the rule engine and
the LLM advisor for edge cases.
"""
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.config import settings


def infer_semantic_type(series: pd.Series) -> str:
    """Goes beyond pandas dtype to guess what a column *means*."""
    non_null = series.dropna()
    if non_null.empty:
        return "empty"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_numeric_dtype(series):
        unique_vals = non_null.unique()
        if set(unique_vals).issubset({0, 1}):
            return "boolean"
        return "numeric"

    # Try datetime parsing for object columns
    if non_null.dtype == object:
        sample = non_null.head(50)
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() > 0.8:
                return "datetime"
        except Exception:
            pass

        # Identifier heuristic: near-unique strings, often with patterns like IDs/emails
        unique_ratio = non_null.nunique() / max(len(non_null), 1)
        if unique_ratio > 0.95 and len(non_null) > 20:
            return "identifier"

        avg_len = non_null.astype(str).str.len().mean()
        if avg_len > 40:
            return "text"

        return "categorical"

    return "unknown"


def detect_outliers_iqr(series: pd.Series, multiplier: float = None) -> int:
    multiplier = multiplier or settings.OUTLIER_IQR_MULTIPLIER
    clean = series.dropna()
    if clean.empty or not pd.api.types.is_numeric_dtype(clean):
        return 0
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
    return int(((clean < lower) | (clean > upper)).sum())


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    n_rows = len(df)
    columns_profile: List[Dict[str, Any]] = []
    overall_notes: List[str] = []

    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        overall_notes.append(f"{duplicate_rows} duplicate rows detected.")

    if n_rows == 0:
        overall_notes.append("Dataset has zero rows.")

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round(missing_count / n_rows, 4) if n_rows else 0.0
        unique_count = int(series.nunique(dropna=True))
        inferred = infer_semantic_type(series)

        notes = []
        cardinality_flag = None

        if unique_count <= 1:
            notes.append("Constant or near-constant column; likely uninformative.")

        if inferred == "categorical" and unique_count > settings.HIGH_CARDINALITY_THRESHOLD:
            cardinality_flag = "high"
            notes.append(
                f"High-cardinality categorical ({unique_count} unique values) — "
                "one-hot encoding would blow up dimensionality."
            )

        if missing_pct > settings.MISSING_DROP_COLUMN_THRESHOLD:
            notes.append(
                f"{missing_pct:.0%} missing — consider dropping rather than imputing."
            )

        outlier_count = None
        if inferred == "numeric":
            outlier_count = detect_outliers_iqr(series)
            if outlier_count > 0:
                notes.append(f"{outlier_count} potential outliers (IQR rule).")

        if inferred == "identifier":
            notes.append("Looks like an identifier column; recommend excluding from features.")

        sample_values = series.dropna().head(3).tolist()
        # JSON-safety
        sample_values = [
            v.item() if isinstance(v, np.generic) else v for v in sample_values
        ]

        columns_profile.append(
            {
                "name": col,
                "dtype": str(series.dtype),
                "inferred_type": inferred,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
                "cardinality_flag": cardinality_flag,
                "outlier_count": outlier_count,
                "sample_values": sample_values,
                "notes": notes,
            }
        )

    return {
        "n_rows": n_rows,
        "n_columns": len(df.columns),
        "columns": columns_profile,
        "overall_notes": overall_notes,
    }
