from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # LLM настройки
    LLM_PROVIDER: str = "openai"
    OPENAI_API_KEY: Optional[str] = None
    MODEL_NAME: str = "gpt-3.5-turbo"
    OPENAI_BASE_URL: Optional[str] = None
    
    # Embeddings
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    
    # Vector DB
    VECTOR_DB_PATH: str = "./chroma_db"
    
    # Приложение
    APP_NAME: str = "CdekStart RAG Agent"
    DEBUG: bool = True
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

settings = Settings()