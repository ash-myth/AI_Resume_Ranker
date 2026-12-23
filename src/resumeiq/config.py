from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    hf_token: str | None = Field(default=None, alias="HF_TOKEN")
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    nvidia_api_key: str | None = Field(default=None, alias="NVIDIA_API_KEY")
    nvidia_vision_model: str = Field(
        default="nvidia/nemotron-3.5-super-vl-120b-a12b",
        alias="NVIDIA_VISION_MODEL",
    )
    custom_llm_base_url: str | None = Field(default=None, alias="CUSTOM_LLM_BASE_URL")
    custom_llm_api_key: str = Field(default="EMPTY", alias="CUSTOM_LLM_API_KEY")
    custom_llm_model: str | None = Field(default=None, alias="CUSTOM_LLM_MODEL")
    kaggle_api_token: str | None = Field(default=None, alias="KAGGLE_API_TOKEN")

    ocr_render_dpi: int = 150
    ocr_max_pages: int = 4
    ocr_max_retries: int = 3
    ocr_request_timeout: float = 45.0

    device: Literal["auto", "cuda", "cpu"] = Field(default="auto", alias="RESUMEIQ_DEVICE")
    bi_encoder_model: str = Field(default="ash-myth/resumeiq-bge-small-v2", alias="RESUMEIQ_BI_ENCODER")
    fallback_bi_encoder_model: str = "ash-myth/resumeiq-bge-small-v1"
    cross_encoder_model: str | None = Field(default=None, alias="RESUMEIQ_CROSS_ENCODER")
    gpu_cross_encoder_model: str = "ash-myth/resumeiq-reranker-v1"
    fast_cross_encoder_model: str = "ash-myth/resumeiq-minilm-reranker-v1"
    gliner_model: str = Field(default="urchade/gliner_small-v2.1", alias="RESUMEIQ_GLINER_MODEL")
    ner_model: str = Field(default="dslim/bert-base-NER", alias="RESUMEIQ_NER_MODEL")

    use_fp16: bool = True
    gliner_threshold: float = 0.35
    semantic_skill_threshold: float = 0.78
    rrf_k: int = 60

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def resolve_cross_encoder(self, device: str | None = None) -> str:
        if self.cross_encoder_model:
            return self.cross_encoder_model
        dev = device or self.resolve_device()
        return self.gpu_cross_encoder_model if dev == "cuda" else self.fast_cross_encoder_model

    def configure_hf_env(self) -> None:
        if self.hf_token and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = self.hf_token


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.configure_hf_env()
    return settings
