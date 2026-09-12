"""
ML Preprocessing Chatbot API — entrypoint.

Run locally:
    uvicorn app.main:app --reload --port 8000

Then open http://localhost:8000/docs for interactive Swagger UI.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import upload, chat, process

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Upload raw/messy tabular data, tell the bot what algorithm you intend "
        "to train, and get back a cleaned, encoded, scaled dataset ready for "
        "scikit-learn / PyTorch / TensorFlow — plus a full audit log of every "
        "transform applied and why."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router)
app.include_router(chat.router)
app.include_router(process.router)


@app.get("/health")
async def health():
    return {"status": "ok", "version": settings.APP_VERSION}


@app.get("/")
async def root():
    return {
        "message": settings.APP_NAME,
        "workflow": [
            "1. POST /upload  (multipart file) -> session_id + data profile",
            "2. POST /chat    (session_id + algorithm/target, or free-text message) -> repeat until ready_to_process=true",
            "3. POST /process (session_id) -> transform log + download/report URLs",
            "4. GET  /download/{session_id} -> ML-ready CSV",
            "5. GET  /report/{session_id}   -> full transform audit log",
        ],
        "docs": "/docs",
    }
