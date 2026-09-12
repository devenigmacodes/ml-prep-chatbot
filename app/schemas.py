"""
Pydantic schemas for all API request/response bodies.
"""
from typing import Any, Dict, List, Optional
from enum import Enum
from pydantic import BaseModel, Field


class AlgorithmFamily(str, Enum):
    LINEAR_REGRESSION = "linear_regression"
    LOGISTIC_REGRESSION = "logistic_regression"
    DECISION_TREE = "decision_tree"
    RANDOM_FOREST = "random_forest"
    GRADIENT_BOOSTING = "gradient_boosting"   # xgboost / lightgbm / catboost
    SVM = "svm"
    KNN = "knn"
    NAIVE_BAYES = "naive_bayes"
    NEURAL_NETWORK = "neural_network"          # generic deep learning
    KMEANS = "kmeans"
    HIERARCHICAL_CLUSTERING = "hierarchical_clustering"
    DBSCAN = "dbscan"
    PCA = "pca"
    ANOMALY_DETECTION = "anomaly_detection"


class TaskType(str, Enum):
    SUPERVISED_CLASSIFICATION = "supervised_classification"
    SUPERVISED_REGRESSION = "supervised_regression"
    UNSUPERVISED = "unsupervised"
    DEEP_LEARNING = "deep_learning"


# ---------- Upload ----------

class ColumnProfile(BaseModel):
    name: str
    dtype: str
    inferred_type: str          # numeric / categorical / datetime / text / boolean / identifier
    missing_count: int
    missing_pct: float
    unique_count: int
    cardinality_flag: Optional[str] = None   # "high" if above threshold
    outlier_count: Optional[int] = None
    sample_values: List[Any] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class UploadResponse(BaseModel):
    session_id: str
    n_rows: int
    n_columns: int
    columns: List[ColumnProfile]
    overall_notes: List[str] = Field(default_factory=list)
    next_step: str = "Call POST /chat with this session_id to specify your target column and algorithm."


# ---------- Chat ----------

class ChatRequest(BaseModel):
    session_id: str
    message: Optional[str] = None
    target_column: Optional[str] = None
    algorithm: Optional[AlgorithmFamily] = None
    task_type: Optional[TaskType] = None


class ChatResponse(BaseModel):
    session_id: str
    bot_message: str
    awaiting: Optional[str] = None     # which slot is still missing, if any
    ready_to_process: bool = False
    planned_transforms: Optional[Dict[str, Any]] = None


# ---------- Process ----------

class ProcessRequest(BaseModel):
    session_id: str
    use_llm_for_edge_cases: bool = True


class TransformLogEntry(BaseModel):
    column: Optional[str] = None
    action: str
    reason: str
    source: str   # "rule_engine" or "llm_advisor"


class ProcessResponse(BaseModel):
    session_id: str
    n_rows_in: int
    n_rows_out: int
    n_columns_in: int
    n_columns_out: int
    target_column: Optional[str]
    algorithm: AlgorithmFamily
    transform_log: List[TransformLogEntry]
    download_url: str
    report_url: str
