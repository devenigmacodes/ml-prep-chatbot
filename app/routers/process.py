import io
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

from app.core.session import store
from app.core.pipeline import run_pipeline
from app.schemas import ProcessRequest, ProcessResponse, TransformLogEntry, AlgorithmFamily

router = APIRouter(tags=["process"])


@router.post("/process", response_model=ProcessResponse)
async def process_dataset(req: ProcessRequest):
    session = store.get(req.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired.")
    if not session.algorithm:
        raise HTTPException(status_code=400, detail="Algorithm not set yet — call /chat first.")

    target = None if session.target_column in (None, "__NONE__") else session.target_column
    algorithm = AlgorithmFamily(session.algorithm)

    n_rows_in, n_cols_in = session.df.shape

    processed_df, log = run_pipeline(
        df=session.df,
        algorithm=algorithm,
        target_column=target,
        use_llm_for_edge_cases=req.use_llm_for_edge_cases,
    )

    session.processed_df = processed_df
    session.transform_log = log.entries
    store.update(session)

    n_rows_out, n_cols_out = processed_df.shape

    return ProcessResponse(
        session_id=session.session_id,
        n_rows_in=n_rows_in,
        n_columns_in=n_cols_in,
        n_rows_out=n_rows_out,
        n_columns_out=n_cols_out,
        target_column=target,
        algorithm=algorithm,
        transform_log=[TransformLogEntry(**e) for e in log.entries],
        download_url=f"/download/{session.session_id}",
        report_url=f"/report/{session.session_id}",
    )


@router.get("/download/{session_id}")
async def download_processed(session_id: str):
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired.")
    if session.processed_df is None:
        raise HTTPException(status_code=400, detail="No processed data yet — call /process first.")

    buf = io.StringIO()
    session.processed_df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=ml_ready_{session_id[:8]}.csv"},
    )


@router.get("/report/{session_id}")
async def get_report(session_id: str):
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found or expired.")
    if not session.transform_log:
        raise HTTPException(status_code=400, detail="No processing report yet — call /process first.")

    return JSONResponse({
        "session_id": session_id,
        "algorithm": session.algorithm,
        "target_column": session.target_column,
        "transform_log": session.transform_log,
    })
