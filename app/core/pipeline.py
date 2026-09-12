"""
Executes the actual data transformation. This is where rule_engine decisions
and llm_advisor edge-case resolutions get turned into real pandas/sklearn
operations on the DataFrame, with a full audit log of what happened and why.

Design choice: we operate column-by-column and log every action, rather than
building an opaque sklearn ColumnTransformer, because the whole point of this
project is explainability — the user should be able to see exactly why each
column was treated the way it was.
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer, KNNImputer

from app.config import settings
from app.core.rule_engine import get_profile, AlgorithmProfile
from app.core.llm_advisor import advisor
from app.core.profiler import infer_semantic_type, detect_outliers_iqr
from app.schemas import AlgorithmFamily


class TransformLog:
    def __init__(self):
        self.entries: List[Dict[str, str]] = []

    def add(self, action: str, reason: str, column: Optional[str] = None, source: str = "rule_engine"):
        self.entries.append({"column": column, "action": action, "reason": reason, "source": source})


def run_pipeline(
    df: pd.DataFrame,
    algorithm: AlgorithmFamily,
    target_column: Optional[str],
    use_llm_for_edge_cases: bool = True,
) -> Tuple[pd.DataFrame, TransformLog]:
    log = TransformLog()
    profile = get_profile(algorithm)
    work = df.copy()

    # --- 1. Global cleanup ---
    before = len(work)
    work = work.drop_duplicates()
    if len(work) < before:
        log.add("drop_duplicate_rows", f"Removed {before - len(work)} exact duplicate rows.", source="rule_engine")

    constant_cols = [c for c in work.columns if work[c].nunique(dropna=True) <= 1]
    for c in constant_cols:
        if c == target_column:
            continue
        work = work.drop(columns=[c])
        log.add("drop_column", "Constant/near-constant column carries no signal.", column=c)

    high_missing_cols = [
        c for c in work.columns
        if c != target_column and work[c].isna().mean() > settings.MISSING_DROP_COLUMN_THRESHOLD
    ]
    for c in high_missing_cols:
        work = work.drop(columns=[c])
        log.add(
            "drop_column",
            f"Over {settings.MISSING_DROP_COLUMN_THRESHOLD:.0%} missing — imputation would be unreliable.",
            column=c,
        )

    # --- 2. Separate target ---
    y = None
    if target_column and target_column in work.columns:
        y = work[target_column]
        work = work.drop(columns=[target_column])

    # --- 3. Per-column resolution + transform ---
    feature_cols = list(work.columns)
    for col in feature_cols:
        series = work[col]
        inferred = infer_semantic_type(series)
        needs_llm_decision = (
            inferred == "identifier"
            or inferred == "datetime"
            or inferred == "text"
            or (inferred == "categorical" and series.nunique(dropna=True) > settings.HIGH_CARDINALITY_THRESHOLD)
        )

        if needs_llm_decision:
            col_profile = {
                "name": col,
                "dtype": str(series.dtype),
                "inferred_type": inferred,
                "missing_pct": round(float(series.isna().mean()), 4),
                "unique_count": int(series.nunique(dropna=True)),
                "cardinality_flag": "high" if inferred == "categorical" and series.nunique() > settings.HIGH_CARDINALITY_THRESHOLD else None,
                "sample_values": series.dropna().astype(str).head(3).tolist(),
            }
            if use_llm_for_edge_cases:
                decision = advisor.resolve_ambiguous_column(col_profile, algorithm.value, None)
                source = "llm_advisor" if advisor.enabled else "rule_engine"
            else:
                decision = advisor._fallback(col_profile)
                source = "rule_engine"

            work, log = _apply_edge_case_action(work, col, decision, log, source)
            continue

        if inferred == "numeric":
            work, log = _process_numeric(work, col, profile, algorithm, log)
        elif inferred in ("categorical", "boolean"):
            work, log = _process_categorical(work, col, profile, log)
        # datetime/text/identifier already handled above via LLM/fallback branch

    # --- 4. Reattach target ---
    if y is not None:
        if profile.needs_target:
            y_aligned = y.loc[work.index]
            y_clean = _process_target(y_aligned, algorithm, log, target_column)
            work[target_column] = y_clean
        else:
            log.add(
                "drop_target_column",
                f"{algorithm.value} is unsupervised — target column excluded from feature space.",
                column=target_column,
            )

    # --- 5. Dimensionality note (advisory, not automatically applied) ---
    n_features = len([c for c in work.columns if c != target_column])
    if profile.recommend_dim_reduction_above_features and n_features > profile.recommend_dim_reduction_above_features:
        log.add(
            "recommendation",
            f"{n_features} features exceeds the comfort threshold ({profile.recommend_dim_reduction_above_features}) "
            f"for {algorithm.value}; consider PCA or feature selection before training.",
            source="rule_engine",
        )

    return work, log


def _apply_edge_case_action(
    work: pd.DataFrame, col: str, decision: Dict[str, Any], log: TransformLog, source: str
) -> Tuple[pd.DataFrame, TransformLog]:
    action = decision.get("action", "keep_as_is")
    reason = decision.get("reason", "")

    if action == "drop":
        work = work.drop(columns=[col])
    elif action == "extract_datetime_features":
        parsed = pd.to_datetime(work[col], errors="coerce")
        work[f"{col}_year"] = parsed.dt.year
        work[f"{col}_month"] = parsed.dt.month
        work[f"{col}_day"] = parsed.dt.day
        work[f"{col}_weekday"] = parsed.dt.weekday
        work = work.drop(columns=[col])
    elif action == "frequency_encode":
        freq = work[col].value_counts(normalize=True)
        work[col] = work[col].map(freq).fillna(0.0)
    elif action == "onehot":
        dummies = pd.get_dummies(work[col], prefix=col, dummy_na=False)
        work = pd.concat([work.drop(columns=[col]), dummies], axis=1)
    elif action == "ordinal":
        codes, _ = pd.factorize(work[col])
        work[col] = codes
    # "keep_as_is" -> no-op

    log.add(action, reason, column=col, source=source)
    return work, log


def _process_numeric(
    work: pd.DataFrame, col: str, profile: AlgorithmProfile, algorithm: AlgorithmFamily, log: TransformLog
) -> Tuple[pd.DataFrame, TransformLog]:
    series = work[col]

    # Missing value imputation
    if series.isna().any():
        if profile.missing_strategy_numeric == "knn":
            imputer = KNNImputer(n_neighbors=5)
            work[[col]] = imputer.fit_transform(work[[col]])
            log.add("impute_knn", "KNN imputation chosen for distance-based algorithm consistency.", column=col)
        else:
            strategy = profile.missing_strategy_numeric if profile.missing_strategy_numeric != "drop" else "median"
            imputer = SimpleImputer(strategy=strategy)
            work[[col]] = imputer.fit_transform(work[[col]])
            log.add(f"impute_{strategy}", f"Filled missing numeric values with column {strategy}.", column=col)

    # Outlier handling — never touch outliers for anomaly detection, they ARE the signal
    if profile.sensitive_to_outliers and algorithm != AlgorithmFamily.ANOMALY_DETECTION:
        outlier_count = detect_outliers_iqr(work[col])
        if outlier_count > 0:
            q1, q3 = work[col].quantile(0.25), work[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - settings.OUTLIER_IQR_MULTIPLIER * iqr, q3 + settings.OUTLIER_IQR_MULTIPLIER * iqr
            work[col] = work[col].clip(lower=lower, upper=upper)
            log.add(
                "clip_outliers",
                f"Clipped {outlier_count} outliers to [{lower:.3g}, {upper:.3g}] (IQR rule) — "
                f"{algorithm.value} is sensitive to extreme values.",
                column=col,
            )

    # Scaling
    if profile.requires_scaling:
        scaler = StandardScaler() if profile.scaling_method == "standard" else MinMaxScaler()
        work[[col]] = scaler.fit_transform(work[[col]])
        log.add(
            f"scale_{profile.scaling_method}",
            f"{algorithm.value} requires scaled input ({profile.notes})",
            column=col,
        )

    return work, log


def _process_categorical(
    work: pd.DataFrame, col: str, profile: AlgorithmProfile, log: TransformLog
) -> Tuple[pd.DataFrame, TransformLog]:
    series = work[col]

    if series.isna().any():
        if profile.missing_strategy_categorical == "constant_unknown":
            work[col] = series.fillna("__UNKNOWN__")
            log.add("impute_constant", "Filled missing categories with '__UNKNOWN__' sentinel.", column=col)
        else:
            mode_val = series.mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else "__UNKNOWN__"
            work[col] = series.fillna(fill_val)
            log.add("impute_mode", f"Filled missing categories with the most frequent value ('{fill_val}').", column=col)

    if profile.categorical_encoding == "onehot":
        dummies = pd.get_dummies(work[col], prefix=col, dummy_na=False)
        work = pd.concat([work.drop(columns=[col]), dummies], axis=1)
        log.add("onehot_encode", "One-hot encoding avoids implying false ordinal relationships.", column=col)
    else:  # ordinal
        codes, _ = pd.factorize(work[col])
        work[col] = codes
        log.add("ordinal_encode", "Tree-based models split on thresholds; integer codes work fine and avoid dimensionality blowup.", column=col)

    return work, log


def _process_target(y: pd.Series, algorithm: AlgorithmFamily, log: TransformLog, target_column: str) -> pd.Series:
    inferred = infer_semantic_type(y)
    if inferred in ("categorical", "boolean"):
        codes, uniques = pd.factorize(y)
        log.add(
            "encode_target",
            f"Target encoded to integer labels {list(uniques)} -> {list(range(len(uniques)))}.",
            column=target_column,
        )
        return codes
    # numeric target (regression) — left as-is, no scaling (keeps interpretability of predictions)
    if y.isna().any():
        y = y.fillna(y.median())
        log.add("impute_target_median", "Filled missing target values with median (rows with missing target are otherwise unusable).", column=target_column)
    return y
