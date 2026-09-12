"""
The rule engine encodes domain knowledge about what each algorithm family
needs from its input data. This is the deterministic backbone; the LLM
advisor is only consulted for cases the rules can't confidently resolve
(see core/llm_advisor.py and pipeline.py).

Each AlgorithmProfile describes requirements as flags the pipeline builder
consumes directly — this keeps "knowledge" and "execution" separate.
"""
from dataclasses import dataclass
from typing import Optional

from app.schemas import AlgorithmFamily


@dataclass
class AlgorithmProfile:
    requires_scaling: bool
    scaling_method: Optional[str]          # "standard" | "minmax" | None
    categorical_encoding: str               # "onehot" | "ordinal" | "target" | "native"
    sensitive_to_outliers: bool
    handles_missing_natively: bool
    missing_strategy_numeric: str           # "mean" | "median" | "knn" | "drop"
    missing_strategy_categorical: str       # "mode" | "constant_unknown" | "drop"
    needs_target: bool
    recommend_dim_reduction_above_features: Optional[int]  # None = never suggest
    notes: str


RULES = {
    AlgorithmFamily.LINEAR_REGRESSION: AlgorithmProfile(
        requires_scaling=True, scaling_method="standard",
        categorical_encoding="onehot", sensitive_to_outliers=True,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="mode", needs_target=True,
        recommend_dim_reduction_above_features=50,
        notes="Linear models assume roughly linear, additive relationships and are sensitive to feature scale and outliers.",
    ),
    AlgorithmFamily.LOGISTIC_REGRESSION: AlgorithmProfile(
        requires_scaling=True, scaling_method="standard",
        categorical_encoding="onehot", sensitive_to_outliers=True,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="mode", needs_target=True,
        recommend_dim_reduction_above_features=50,
        notes="Logistic regression converges faster and regularizes more sensibly on scaled features.",
    ),
    AlgorithmFamily.DECISION_TREE: AlgorithmProfile(
        requires_scaling=False, scaling_method=None,
        categorical_encoding="ordinal", sensitive_to_outliers=False,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="constant_unknown", needs_target=True,
        recommend_dim_reduction_above_features=None,
        notes="Trees split on thresholds, so scale is irrelevant and outliers rarely distort splits much.",
    ),
    AlgorithmFamily.RANDOM_FOREST: AlgorithmProfile(
        requires_scaling=False, scaling_method=None,
        categorical_encoding="ordinal", sensitive_to_outliers=False,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="constant_unknown", needs_target=True,
        recommend_dim_reduction_above_features=None,
        notes="Ensembles of trees inherit the same scale/outlier insensitivity as single trees.",
    ),
    AlgorithmFamily.GRADIENT_BOOSTING: AlgorithmProfile(
        requires_scaling=False, scaling_method=None,
        categorical_encoding="ordinal", sensitive_to_outliers=False,
        handles_missing_natively=True, missing_strategy_numeric="median",
        missing_strategy_categorical="constant_unknown", needs_target=True,
        recommend_dim_reduction_above_features=None,
        notes="XGBoost/LightGBM/CatBoost can handle missing values and unscaled features natively; we still impute for portability.",
    ),
    AlgorithmFamily.SVM: AlgorithmProfile(
        requires_scaling=True, scaling_method="standard",
        categorical_encoding="onehot", sensitive_to_outliers=True,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="mode", needs_target=True,
        recommend_dim_reduction_above_features=100,
        notes="SVMs are distance/margin based — unscaled features distort the decision boundary badly.",
    ),
    AlgorithmFamily.KNN: AlgorithmProfile(
        requires_scaling=True, scaling_method="standard",
        categorical_encoding="onehot", sensitive_to_outliers=True,
        handles_missing_natively=False, missing_strategy_numeric="knn",
        missing_strategy_categorical="mode", needs_target=True,
        recommend_dim_reduction_above_features=30,
        notes="Pure distance-based — scaling is mandatory and curse-of-dimensionality hits hard with many features.",
    ),
    AlgorithmFamily.NAIVE_BAYES: AlgorithmProfile(
        requires_scaling=False, scaling_method=None,
        categorical_encoding="ordinal", sensitive_to_outliers=False,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="mode", needs_target=True,
        recommend_dim_reduction_above_features=None,
        notes="Assumes feature independence; scaling doesn't change relative probabilities but some variants need non-negative input.",
    ),
    AlgorithmFamily.NEURAL_NETWORK: AlgorithmProfile(
        requires_scaling=True, scaling_method="minmax",
        categorical_encoding="onehot", sensitive_to_outliers=True,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="constant_unknown", needs_target=True,
        recommend_dim_reduction_above_features=None,
        notes="Gradient-based optimization is much more stable on normalized inputs; high-cardinality categoricals are better as embeddings than one-hot if very large.",
    ),
    AlgorithmFamily.KMEANS: AlgorithmProfile(
        requires_scaling=True, scaling_method="standard",
        categorical_encoding="onehot", sensitive_to_outliers=True,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="mode", needs_target=False,
        recommend_dim_reduction_above_features=20,
        notes="K-Means uses Euclidean distance directly, so unscaled features dominate the clustering by magnitude alone.",
    ),
    AlgorithmFamily.HIERARCHICAL_CLUSTERING: AlgorithmProfile(
        requires_scaling=True, scaling_method="standard",
        categorical_encoding="onehot", sensitive_to_outliers=True,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="mode", needs_target=False,
        recommend_dim_reduction_above_features=20,
        notes="Linkage distances are scale-sensitive in the same way as K-Means.",
    ),
    AlgorithmFamily.DBSCAN: AlgorithmProfile(
        requires_scaling=True, scaling_method="standard",
        categorical_encoding="onehot", sensitive_to_outliers=False,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="mode", needs_target=False,
        recommend_dim_reduction_above_features=20,
        notes="Density-based, so scaling matters for the epsilon radius to mean the same thing across dimensions; it's naturally robust to label-level outliers since it labels them as noise.",
    ),
    AlgorithmFamily.PCA: AlgorithmProfile(
        requires_scaling=True, scaling_method="standard",
        categorical_encoding="onehot", sensitive_to_outliers=True,
        handles_missing_natively=False, missing_strategy_numeric="mean",
        missing_strategy_categorical="mode", needs_target=False,
        recommend_dim_reduction_above_features=None,
        notes="PCA is a variance-maximizing rotation, so unscaled high-variance columns would dominate components purely due to units.",
    ),
    AlgorithmFamily.ANOMALY_DETECTION: AlgorithmProfile(
        requires_scaling=True, scaling_method="standard",
        categorical_encoding="onehot", sensitive_to_outliers=False,
        handles_missing_natively=False, missing_strategy_numeric="median",
        missing_strategy_categorical="constant_unknown", needs_target=False,
        recommend_dim_reduction_above_features=None,
        notes="Outliers ARE the signal here, so we never clip/remove them — only scale and impute.",
    ),
}


def get_profile(algorithm: AlgorithmFamily) -> AlgorithmProfile:
    return RULES[algorithm]
