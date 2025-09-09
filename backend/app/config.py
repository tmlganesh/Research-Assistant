"""
Configuration settings for the RAG application
"""

from pydantic_settings import BaseSettings
from functools import lru_cache
import os
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Qdrant Cloud settings
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection_name: str = "documents"
    
    # HuggingFace API settings
    hf_api_token: str
    hf_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    hf_api_url: str = "https://api-inference.huggingface.co/models/sentence-transformers/all-MiniLM-L6-v2"
    
    # OpenRouter API settings
    openrouter_api_key: str
    openrouter_api_url: str = "https://openrouter.ai/api/v1/chat/completions"
    openrouter_model: str = "anthropic/claude-3-sonnet"
    
    # Application settings
    max_chunk_size: int = 512
    chunk_overlap: int = 50
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()
