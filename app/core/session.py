"""
Lightweight session store. Each session holds:
- the raw uploaded DataFrame (persisted to disk as parquet for durability)
- profiling results
- chat slots (target_column, algorithm, task_type)
- transform log produced during processing

For a production deployment, swap this for Redis / a database. The interface
(get/create/update/delete) is kept narrow on purpose so that swap is a
one-file change.
"""
import uuid
import time
import pickle
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from app.config import settings


@dataclass
class Session:
    session_id: str
    df: pd.DataFrame
    profile: List[Dict[str, Any]] = field(default_factory=list)
    overall_notes: List[str] = field(default_factory=list)
    target_column: Optional[str] = None
    algorithm: Optional[str] = None
    task_type: Optional[str] = None
    transform_log: List[Dict[str, Any]] = field(default_factory=list)
    processed_df: Optional[pd.DataFrame] = None
    created_at: float = field(default_factory=time.time)

    def is_expired(self) -> bool:
        return (time.time() - self.created_at) > settings.SESSION_TTL_HOURS * 3600


class SessionStore:
    """In-memory store with disk backup so a process restart doesn't nuke active sessions."""

    def __init__(self):
        self._sessions: Dict[str, Session] = {}

    def _path(self, session_id: str):
        return settings.SESSION_DIR / f"{session_id}.pkl"

    def create(self, df: pd.DataFrame) -> Session:
        session_id = str(uuid.uuid4())
        session = Session(session_id=session_id, df=df)
        self._sessions[session_id] = session
        self._persist(session)
        return session

    def get(self, session_id: str) -> Optional[Session]:
        session = self._sessions.get(session_id)
        if session is None:
            session = self._load(session_id)
            if session is not None:
                self._sessions[session_id] = session
        if session is not None and session.is_expired():
            self.delete(session_id)
            return None
        return session

    def update(self, session: Session) -> None:
        self._sessions[session.session_id] = session
        self._persist(session)

    def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        path = self._path(session_id)
        if path.exists():
            path.unlink()

    def _persist(self, session: Session) -> None:
        try:
            with open(self._path(session.session_id), "wb") as f:
                pickle.dump(session, f)
        except Exception:
            # Disk persistence is best-effort; in-memory store still works.
            pass

    def _load(self, session_id: str) -> Optional[Session]:
        path = self._path(session_id)
        if not path.exists():
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None


store = SessionStore()
