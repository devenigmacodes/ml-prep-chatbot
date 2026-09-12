"""
Since this is an API-only chatbot (no UI), "chat" here means a slot-filling
conversation over HTTP: the client can either pass structured fields
(target_column, algorithm, task_type) directly, or free-text `message` which
we do lightweight NLU on to extract those same slots. Either way, /chat is
idempotent and re-callable — call it repeatedly as the user supplies more
info, and it tells you what's still missing via `awaiting`.
"""
import re
from fastapi import APIRouter, HTTPException

from app.core.session import store
from app.core.rule_engine import get_profile
from app.schemas import ChatRequest, ChatResponse, AlgorithmFamily, TaskType

router = APIRouter(tags=["chat"])

_ALGO_KEYWORDS = {
    AlgorithmFamily.LINEAR_REGRESSION: ["linear regression", "linear reg"],
    AlgorithmFamily.LOGISTIC_REGRESSION: ["logistic regression", "logistic reg"],
    AlgorithmFamily.DECISION_TREE: ["decision tree"],
    AlgorithmFamily.RANDOM_FOREST: ["random forest"],
    AlgorithmFamily.GRADIENT_BOOSTING: ["xgboost", "lightgbm", "catboost", "gradient boosting", "boosting"],
    AlgorithmFamily.SVM: ["svm", "support vector"],
    AlgorithmFamily.KNN: ["knn", "k-nearest", "nearest neighbor"],
    AlgorithmFamily.NAIVE_BAYES: ["naive bayes"],
    AlgorithmFamily.NEURAL_NETWORK: ["neural network", "deep learning", "cnn", "rnn", "transformer", "mlp"],
    AlgorithmFamily.KMEANS: ["kmeans", "k-means"],
    AlgorithmFamily.HIERARCHICAL_CLUSTERING: ["hierarchical clustering", "agglomerative"],
    AlgorithmFamily.DBSCAN: ["dbscan"],
    AlgorithmFamily.PCA: ["pca", "principal component"],
    AlgorithmFamily.ANOMALY_DETECTION: ["anomaly detection", "outlier detection", "fraud detection"],
}

_UNSUPERVISED = {
    AlgorithmFamily.KMEANS, AlgorithmFamily.HIERARCHICAL_CLUSTERING,
    AlgorithmFamily.DBSCAN, AlgorithmFamily.PCA, AlgorithmFamily.ANOMALY_DETECTION,
}


def _extract_algorithm(text: str):
    text = text.lower()
    for algo, keywords in _ALGO_KEYWORDS.items():
        if any(k in text for k in keywords):
            return algo
    return None


def _extract_target(text: str, known_columns):
    patterns = [
        r"target(?: column)? (?:is|=)\s*['\"]?([A-Za-z0-9_]+)",
        r"predict(?:ing)?\s+['\"]?([A-Za-z0-9_]+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m and m.group(1) in known_columns:
            return m.group(1)
    return None


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session = store.get(req.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired. Upload data first via /upload.")

    known_columns = [c["name"] for c in session.profile]

    # Apply structured fields directly if given
    if req.algorithm:
        session.algorithm = req.algorithm.value
    if req.target_column:
        if req.target_column not in known_columns:
            raise HTTPException(status_code=400, detail=f"'{req.target_column}' is not a column in this dataset.")
        session.target_column = req.target_column
    if req.task_type:
        session.task_type = req.task_type.value

    # Lightweight NLU on free text if slots still open
    if req.message:
        if not session.algorithm:
            found_algo = _extract_algorithm(req.message)
            if found_algo:
                session.algorithm = found_algo.value
        if not session.target_column:
            found_target = _extract_target(req.message, known_columns)
            if found_target:
                session.target_column = found_target
        if "no target" in req.message.lower() or "unsupervised" in req.message.lower():
            session.target_column = "__NONE__"

    store.update(session)

    # Determine what's still missing
    algo_profile = get_profile(AlgorithmFamily(session.algorithm)) if session.algorithm else None

    if not session.algorithm:
        return ChatResponse(
            session_id=session.session_id,
            bot_message=(
                "Got your data. What algorithm or model family do you plan to use? "
                "(e.g. random_forest, logistic_regression, kmeans, neural_network, svm, knn, pca, dbscan...)"
            ),
            awaiting="algorithm",
            ready_to_process=False,
        )

    if algo_profile.needs_target and not session.target_column:
        return ChatResponse(
            session_id=session.session_id,
            bot_message=(
                f"Got it, {session.algorithm} it is. Which column is your target/label "
                f"(what you're predicting)? Available columns: {', '.join(known_columns)}"
            ),
            awaiting="target_column",
            ready_to_process=False,
        )

    target = None if session.target_column == "__NONE__" else session.target_column

    return ChatResponse(
        session_id=session.session_id,
        bot_message=(
            f"Ready to process for {session.algorithm}"
            f"{f' predicting `{target}`' if target else ' (unsupervised — no target needed)'}. "
            "Call POST /process with this session_id when ready."
        ),
        awaiting=None,
        ready_to_process=True,
        planned_transforms={
            "scaling": algo_profile.scaling_method if algo_profile.requires_scaling else None,
            "categorical_encoding": algo_profile.categorical_encoding,
            "outlier_handling": "clip (IQR)" if algo_profile.sensitive_to_outliers else "untouched",
            "missing_numeric": algo_profile.missing_strategy_numeric,
            "missing_categorical": algo_profile.missing_strategy_categorical,
            "rationale": algo_profile.notes,
        },
    )
