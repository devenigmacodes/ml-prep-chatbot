"""
End-to-end test of the full /upload -> /chat -> /process -> /download flow,
run against two different algorithm families to confirm the rule engine
actually changes behavior (e.g. scaling for KNN vs. no scaling for Random
Forest).
"""
import io
import pathlib

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
SAMPLE_PATH = pathlib.Path(__file__).parent / "sample_messy_data.csv"


def _upload():
    with open(SAMPLE_PATH, "rb") as f:
        resp = client.post("/upload", files={"file": ("sample_messy_data.csv", f, "text/csv")})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_upload_profiles_correctly():
    data = _upload()
    assert data["n_rows"] == 23
    col_names = {c["name"] for c in data["columns"]}
    assert {"age", "income", "city", "purchased", "customer_id"}.issubset(col_names)

    age_col = next(c for c in data["columns"] if c["name"] == "age")
    assert age_col["missing_count"] == 1

    id_col = next(c for c in data["columns"] if c["name"] == "customer_id")
    assert id_col["inferred_type"] == "identifier"


def test_chat_slot_filling_via_freetext():
    session_id = _upload()["session_id"]

    resp1 = client.post("/chat", json={"session_id": session_id, "message": "I want to use random forest"})
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["awaiting"] == "target_column"

    resp2 = client.post("/chat", json={"session_id": session_id, "message": "predict purchased"})
    body2 = resp2.json()
    assert body2["ready_to_process"] is True
    assert body2["planned_transforms"]["scaling"] is None  # trees don't need scaling


def test_full_pipeline_random_forest():
    session_id = _upload()["session_id"]
    client.post("/chat", json={"session_id": session_id, "algorithm": "random_forest", "target_column": "purchased"})

    resp = client.post("/process", json={"session_id": session_id})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["target_column"] == "purchased"
    assert any(e["action"] == "drop" and e["column"] == "customer_id" for e in body["transform_log"])

    dl = client.get(f"/download/{session_id}")
    assert dl.status_code == 200
    df = pd.read_csv(io.StringIO(dl.text))
    assert df.isna().sum().sum() == 0          # nothing left unimputed
    assert "purchased" in df.columns
    assert "customer_id" not in df.columns      # identifier correctly dropped


def test_full_pipeline_knn_applies_scaling():
    session_id = _upload()["session_id"]
    client.post("/chat", json={"session_id": session_id, "algorithm": "knn", "target_column": "purchased"})
    resp = client.post("/process", json={"session_id": session_id})
    body = resp.json()
    assert any("scale" in e["action"] for e in body["transform_log"])


def test_unsupervised_drops_target_requirement():
    session_id = _upload()["session_id"]
    resp = client.post("/chat", json={"session_id": session_id, "message": "kmeans clustering, no target needed"})
    body = resp.json()
    assert body["ready_to_process"] is True


def test_missing_session_returns_404():
    resp = client.post("/chat", json={"session_id": "does-not-exist", "algorithm": "knn"})
    assert resp.status_code == 404
