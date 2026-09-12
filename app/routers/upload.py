from fastapi import APIRouter, UploadFile, File, HTTPException

from app.core.data_loader import load_dataframe, UnsupportedFileError
from app.core.profiler import profile_dataframe
from app.core.session import store
from app.schemas import UploadResponse, ColumnProfile

router = APIRouter(tags=["upload"])


@router.post("/upload", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    raw_bytes = await file.read()

    try:
        df = load_dataframe(file.filename, raw_bytes)
    except UnsupportedFileError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {e}")

    if df.empty or len(df.columns) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file produced an empty dataset.")

    session = store.create(df)
    profile = profile_dataframe(df)
    session.profile = profile["columns"]
    session.overall_notes = profile["overall_notes"]
    store.update(session)

    return UploadResponse(
        session_id=session.session_id,
        n_rows=profile["n_rows"],
        n_columns=profile["n_columns"],
        columns=[ColumnProfile(**c) for c in profile["columns"]],
        overall_notes=profile["overall_notes"],
    )
