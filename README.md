# ML Preprocessing Chatbot API

An API-only chatbot that takes **raw, messy, undetermined tabular data**, asks
what algorithm you intend to train, and returns a cleaned dataset that's
ready for `model.fit()` — whether that's scikit-learn, PyTorch, or
TensorFlow. Every transform it applies is logged with a plain-English reason,
so the output is auditable, not a black box.

## How the "intelligence" works

This is a **hybrid system**, deliberately:

- **Rule engine** (`app/core/rule_engine.py`) is the primary decision-maker.
  It encodes known ML facts as data, e.g. "SVMs need scaled features," "tree
  models don't," "K-Means is distance-based so unscaled features dominate
  the clusters by magnitude alone." This is deterministic, fast, free, and
  fully explainable.
- **LLM advisor** (`app/core/llm_advisor.py`) is consulted **only** for
  specific edge cases the rules can't confidently resolve on their own:
  - A categorical column with very high cardinality — one-hot vs. frequency
    encoding vs. dropping it?
  - A column that might be a meaningless identifier or a meaningful
    categorical (e.g. `zip_code`).
  - Ambiguous datetime columns — extract features, or drop?
  - Free text columns.

  If `ANTHROPIC_API_KEY` isn't set, the LLM path is automatically disabled
  and a deterministic fallback rule is used instead — the pipeline never
  breaks or blocks on LLM availability.

## Workflow

```
1. POST /upload   (multipart file: .csv/.tsv/.xlsx/.json/.parquet)
   -> session_id + a full data profile (types, missingness, outliers, cardinality)

2. POST /chat     (session_id + algorithm/target_column, OR free-text message)
   -> call repeatedly as the user supplies info; tells you what's still missing
   -> once `ready_to_process: true`, also returns the planned transform summary

3. POST /process  (session_id)
   -> executes the pipeline, returns a full transform_log + download/report URLs

4. GET /download/{session_id}   -> the ML-ready CSV
5. GET /report/{session_id}     -> the full audit log as JSON
```

### Example: structured chat (no free text needed)

```bash
curl -X POST localhost:8000/upload -F "file=@data.csv"
# age,monthly_spend,churned
22,299,0
28,499,0
35,699,1
41,899,1
26,349,0
50,999,1

curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id":"abc123","algorithm":"random_forest","target_column":"churned"}'

curl -X POST localhost:8000/process -H "Content-Type: application/json" \
  -d '{"session_id":"abc123"}'

curl -O -J localhost:8000/download/abc123
```

### Example: free-text chat

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"session_id":"abc123","message":"I want to use kmeans, no target column needed"}'
```

## Supported algorithm families

`linear_regression`, `logistic_regression`, `decision_tree`,
`random_forest`, `gradient_boosting` (XGBoost/LightGBM/CatBoost),
`svm`, `knn`, `naive_bayes`, `neural_network` (generic deep learning),
`kmeans`, `hierarchical_clustering`, `dbscan`, `pca`, `anomaly_detection`.

Each maps to a concrete `AlgorithmProfile` in `rule_engine.py` — scaling
method, categorical encoding strategy, outlier sensitivity, missing-value
strategy, and a dimensionality-reduction recommendation threshold. Adding a
new algorithm is a matter of adding one more entry to that dict.

## What gets logged

Every single transform — column drops, imputations, encodings, scaling,
outlier clipping, target encoding — is recorded as:

```json
{"column": "age", "action": "clip_outliers", "reason": "Clipped 1 outliers to [...] (IQR rule) — knn is sensitive to extreme values.", "source": "rule_engine"}
```

`source` is either `"rule_engine"` (deterministic) or `"llm_advisor"`
(resolved by Claude for an ambiguous column), so you always know which path
made which call.

## Running locally

```bash
pip install -r requirements.txt
cp .env.example .env        # optional — only needed for LLM edge-case resolution
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` for interactive Swagger UI.

## Running tests

```bash
pytest tests/ -v
```

## Deployment (Docker)

```bash
cp .env.example .env        # set ANTHROPIC_API_KEY if you want LLM edge-case resolution
docker compose up --build
```

The API will be live at `http://localhost:8000`. Sessions persist to
`./data/sessions` (mounted as a volume) so a container restart doesn't lose
in-flight work.

## Production notes / next steps

- **Session store**: currently in-memory + pickle-to-disk for simplicity.
  Swap `app/core/session.py` for Redis or a database for multi-instance
  deployments — the `SessionStore` interface (`create/get/update/delete`) is
  narrow on purpose to make that swap a one-file change.
- **Auth**: none included. Add an API key or OAuth dependency in
  `app/main.py` before exposing this publicly.
- **Large files**: current implementation loads the whole DataFrame into
  memory; for very large datasets, consider chunked/streaming processing.
- **NLU in `/chat`**: free-text parsing is currently keyword/regex-based for
  speed and zero cost. It can be swapped for an LLM-based intent extractor by
  following the same pattern as `llm_advisor.py`.
