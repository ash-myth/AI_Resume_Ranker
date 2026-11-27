from __future__ import annotations

import time
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from resumeiq import __version__
from resumeiq.config import get_settings
from resumeiq.extraction import extract_resume_profile
from resumeiq.ingestion import IngestionMode, parse_document
from resumeiq.retrieval import analyze_jd
from resumeiq.schemas import (
    CandidateEvaluation,
    JobSpec,
    ParsedResume,
    SeniorityTier,
    TelemetrySnapshot,
)
from resumeiq.scoring import rank_candidates

app = FastAPI(
    title="ResumeIQ API",
    version=__version__,
    description="Open-vocabulary layout-aware resume intelligence and two-stage hybrid neural ranking service.",
)


class HealthResponse(BaseModel):
    status: str
    version: str
    device: str
    gpu_name: str | None
    gliner_model: str
    bi_encoder: str
    cross_encoder: str


class RankResponse(BaseModel):
    job_spec: JobSpec
    telemetry: TelemetrySnapshot
    evaluations: list[CandidateEvaluation]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    device = settings.resolve_device()
    gpu_name = None
    if device == "cuda":
        try:
            import torch

            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = None
    return HealthResponse(
        status="ok",
        version=__version__,
        device=device,
        gpu_name=gpu_name,
        gliner_model=settings.gliner_model,
        bi_encoder=settings.bi_encoder_model,
        cross_encoder=settings.resolve_cross_encoder(device),
    )


@app.post("/api/v1/parse", response_model=ParsedResume)
async def parse_resume_endpoint(
    file: Annotated[UploadFile, File(...)],
    use_ner: Annotated[bool, Form()] = False,
    ingestion_mode: Annotated[IngestionMode, Form()] = "auto",
    use_vision_ocr: Annotated[bool, Form()] = False,
    vision_model: Annotated[str | None, Form()] = None,
) -> ParsedResume:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    layout = parse_document(
        raw,
        filename=file.filename or "resume.pdf",
        ingestion_mode=ingestion_mode,
        use_vision_ocr=use_vision_ocr,
        vision_model=vision_model,
    )
    return extract_resume_profile(layout, use_ner=use_ner)


@app.post("/api/v1/rank", response_model=RankResponse)
async def rank_resumes_endpoint(
    job_description: Annotated[str, Form(...)],
    files: Annotated[list[UploadFile], File(...)],
    seniority_tier: Annotated[SeniorityTier | None, Form()] = None,
    use_cross_encoder: Annotated[bool, Form()] = True,
    llm_provider: Annotated[Literal["groq", "nvidia"] | None, Form()] = None,
    ingestion_mode: Annotated[IngestionMode, Form()] = "auto",
    use_vision_ocr: Annotated[bool, Form()] = False,
    vision_model: Annotated[str | None, Form()] = None,
) -> RankResponse:
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="job_description cannot be empty.")
    if not files:
        raise HTTPException(status_code=400, detail="At least one resume file is required.")

    parsed: list[ParsedResume] = []
    ingestion_ms = 0.0
    extraction_ms = 0.0
    for f in files:
        raw = await f.read()
        if not raw:
            continue
        t_ing0 = time.perf_counter()
        layout = parse_document(
            raw,
            filename=f.filename or "resume.pdf",
            ingestion_mode=ingestion_mode,
            use_vision_ocr=use_vision_ocr,
            vision_model=vision_model,
        )
        ingestion_ms += (time.perf_counter() - t_ing0) * 1000.0
        t_ext0 = time.perf_counter()
        parsed.append(extract_resume_profile(layout, use_ner=False, llm_provider=llm_provider))
        extraction_ms += (time.perf_counter() - t_ext0) * 1000.0

    if not parsed:
        raise HTTPException(status_code=400, detail="No readable resume files provided.")

    job_spec = analyze_jd(job_description, seniority_override=seniority_tier)
    evaluations, telemetry = rank_candidates(
        parsed,
        job_spec,
        use_cross_encoder=use_cross_encoder,
        llm_provider=llm_provider,
        ingestion_ms=ingestion_ms,
        extraction_ms=extraction_ms,
    )
    return RankResponse(job_spec=job_spec, telemetry=telemetry, evaluations=evaluations)


def run_server() -> None:
    import uvicorn

    uvicorn.run("resumeiq.api.main:app", host="0.0.0.0", port=8000, reload=False)
