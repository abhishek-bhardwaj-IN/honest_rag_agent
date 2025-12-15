import os
import torch
# explicit V1 import via langchain_core shim
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Data & Paths
    DATASET_NAME: str = "rag-datasets/rag-mini-wikipedia"
    VECTOR_DB_PATH: str = "chroma_db_store"

    # Models
    LLM_MODEL_ID: str = "qwen2:7b"
    EMBEDDING_MODEL_ID: str = "nomic-embed-text"

    # RAG Parameters
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 3

    # Generation
    TEMPERATURE: float = 0.1
    MAX_NEW_TOKENS: int = 256

    # MLflow
    MLFLOW_EXPERIMENT_NAME: str = "RAG_Agent_Evaluation_Ollama"

    # Device
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    class Config:
        # Pydantic V1 Config
        env_file = ".env"
        extra = "ignore"

    # Instantiate the settings


Config = Settings()

print(f"--- Configuration Loaded: Ollama Model {Config.LLM_MODEL_ID} ---")