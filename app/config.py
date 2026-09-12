"""
Central configuration for the ML Preprocessing Chatbot API.
All values are overridable via environment variables (.env file supported).
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class Settings:
    # --- General ---
    APP_NAME: str = "ML Preprocessing Chatbot API"
    APP_VERSION: str = "1.0.0"

    # --- Storage ---
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    SESSION_DIR: Path = BASE_DIR / "data" / "sessions"
    MAX_UPLOAD_MB: int = int(os.getenv("MAX_UPLOAD_MB", 200))

    # --- LLM (used only for ambiguous/edge-case decisions) ---
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "claude-sonnet-4-6")
    LLM_ENABLED: bool = bool(ANTHROPIC_API_KEY)
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", 800))

    # --- Rule engine thresholds (tunable without touching code) ---
    HIGH_CARDINALITY_THRESHOLD: int = int(os.getenv("HIGH_CARDINALITY_THRESHOLD", 20))
    MISSING_DROP_COLUMN_THRESHOLD: float = float(os.getenv("MISSING_DROP_COLUMN_THRESHOLD", 0.6))
    OUTLIER_IQR_MULTIPLIER: float = float(os.getenv("OUTLIER_IQR_MULTIPLIER", 1.5))
    SESSION_TTL_HOURS: int = int(os.getenv("SESSION_TTL_HOURS", 24))


settings = Settings()
settings.SESSION_DIR.mkdir(parents=True, exist_ok=True)
