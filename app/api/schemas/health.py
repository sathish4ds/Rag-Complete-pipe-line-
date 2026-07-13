from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "0.1.0"
    vector_db: str = "chroma"
    num_documents: int = 0
    uptime_seconds: float = 0.0
