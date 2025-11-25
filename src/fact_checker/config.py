import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

@dataclass
class WeaviateConfig:
    class_name: str = os.environ.get("FACT_CLASS", "VerifiedFact")
    weaviate_api_key: str = os.environ.get("WEAVIATE_API_KEY")
    weaviate_url : str = os.environ.get("WEAVIATE_URL")


@dataclass
class EmbeddingConfig:
    model_name: str = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    batch_size: int = int(os.environ.get("EMBED_BATCH", "16"))


@dataclass
class LLMConfig:
    model_name: str = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    api_key: Optional[str] = os.environ.get("GEMINI_API_KEY")
    temperature: float = float(os.environ.get("GEMINI_TEMPERATURE", "0.2"))


@dataclass
class PipelineConfig:
    top_k: int = int(os.environ.get("RETRIEVAL_K", "4"))
    min_confidence: float = float(os.environ.get("MIN_CONFIDENCE", "0.35"))


