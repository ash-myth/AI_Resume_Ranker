# ResumeIQ — Domain-Agnostic Resume Intelligence & Hybrid Neural Ranking Engine

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.4-EE4C2C.svg)](https://pytorch.org/)
[![Hugging Face Model](https://img.shields.io/badge/HF%20Model-ash--myth%2Fresumeiq--bge--small--v1-FFD21E.svg)](https://huggingface.co/ash-myth/resumeiq-bge-small-v1)
[![Tests](https://img.shields.io/badge/Pytest-26%20Passing-brightgreen.svg)]()

**ResumeIQ** is a domain-agnostic document intelligence and two-stage hybrid Information Retrieval (IR) engine for resume parsing and candidate ranking across arbitrary industries (Engineering, Cloud/DevOps, Data Science, Mechanical CAD/FEA, Finance, Operations). It combines **hybrid deterministic + Vision-LLM ingestion** (`PyMuPDF` spatial layout reconstruction + `NVIDIA NIM` Vision-OCR for scanned PDFs and resume images), zero-shot open-vocabulary competency extraction (`GLiNER`), a contrastively fine-tuned bi-encoder (`ash-myth/resumeiq-bge-small-v1`), multi-passage cross-encoder reranking, and universal proof-tiered recruiter scoring behind FastAPI and Streamlit.

---

## Architecture

```
PDF / DOCX / TXT / PNG / JPG / WEBP
   │
   ▼
[1. Hybrid Layout-Aware & Vision-LLM Ingestion]  (src/resumeiq/ingestion/, llm/)
   ├─ Smart Routing (auto / vision_ocr / deterministic):
   │    ├─ Digital PDFs -> PyMuPDF span bounding boxes, XY-cut column ordering, word-box clustering & glyph sanitization
   │    └─ Scanned PDFs (<40 chars) & Images -> NVIDIA NIM Vision-OCR (nemotron-3.5-super-vl-120b-a12b / nemotron-3-nano-omni-30b-a3b-reasoning)
   ├─ Image Normalization: downscales/JPEG-compresses oversized pages (<=1680px), 1-image/request compliance
   └─ Markdown-to-LayoutLine adapter preserving column reading order, headings, & bullets for downstream NLP
   │
   ▼
[2. Open-Vocabulary Entity, Proof-Tiered Competency & Impact Extraction]  (src/resumeiq/extraction/)
   ├─ Zero-shot GLiNER (urchade/gliner_small-v2.1): technical skills, tools/software, methodologies, certifications
   ├─ Proof Tiering: 1.0x when demonstrated in Work/Projects/Certs vs. 0.45x Skills-list only
   ├─ Universal Signals: Quantified Impact Density (%, $, x, ± tolerances, scale metrics) & Evidence Bullet Ratio
   ├─ Compound sectioner, multi-semester SGPA averaging, Production vs. Guided-Training separation
   └─ Opt-in LLM-Rubric Judge (0-3 domain-neutral rubric + verbatim quote verification via Groq GPT-OSS-120B / NVIDIA NIM Nemotron-3.5)
   │
   ▼
[3. Two-Stage Hybrid IR & Seniority Calibration]  (src/resumeiq/retrieval/, scoring/)
   ├─ Stage 1: Proof-weighted BM25+  +  Requirement-to-Bullet MaxSim (ash-myth/resumeiq-bge-small-v1)
   ├─ Semantic Skill Matching: Bi-Encoder cosine alignment (>= 0.78) bridging acronyms/synonyms
   ├─ Fusion: Reciprocal Rank Fusion (RRF, k=60)
   ├─ Stage 2: Multi-Passage Cross-Encoder Top-2 Pooling (device-aware: bge-reranker-base on CUDA, MiniLM on CPU)
   └─ Domain-agnostic seniority calibration (intern_entry / mid_level / senior_lead)
   │
   ▼
[4. Serving, Observability & Evaluation]  (src/resumeiq/api/, ui/, eval/)
   ├─ FastAPI REST service (/health, /api/v1/parse, /api/v1/rank with ingestion_mode & vision_model controls)
   ├─ Streamlit ML Console (Score Attribution, Rank-Shift, Bullet Alignment, Telemetry, Pipeline Execution Logs)
   ├─ Offline IR Benchmark (NDCG@k, MRR, Spearman rho, Extraction Accuracy)
   └─ GitHub Actions Playwright keep-alive workflow (.github/workflows/keepalive.yml)
```

---

## Multimodal Vision-LLM Ingestion (`NVIDIA NIM`)

Digital text PDFs run 100% locally via `PyMuPDF` in milliseconds, while scanned PDFs and image resumes (`PNG`, `JPG`, `JPEG`, `WEBP`) route through `src/resumeiq/ingestion/vlm_ocr.py` and `src/resumeiq/llm/client.py`:

| Mode | Behavior |
| :--- | :--- |
| **`auto`** *(Default)* | Parses PDFs locally via PyMuPDF; automatically upgrades low-text/scanned PDFs (`< 40` extracted chars) and uploaded images to Vision-OCR when `NVIDIA_API_KEY` is configured. |
| **`vision_ocr`** | Renders PDF pages (`150 DPI`, up to `ocr_max_pages=4`) or uploaded images directly to Vision-OCR, falling back cleanly to PyMuPDF if the API is unavailable. |
| **`deterministic`** | Strict local `PyMuPDF` / `python-docx` / plain-text pipeline with zero external API calls. |

- **Supported Vision-OCR Models (NVIDIA NIM)**: `nvidia/nemotron-3.5-super-vl-120b-a12b` *(default)* and `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` (plus configurable `CUSTOM_LLM_BASE_URL` for OpenAI-compatible VLM endpoints).
- **Reliability Engineering**: Resizes/JPEG-compresses oversized images (`<= 1680px`), sets `enable_thinking=False` via `extra_body` so reasoning models do not exhaust token budgets before emitting OCR text, uses jittered exponential backoff on `429`/5xx errors, and converts reading-order Markdown back into styled `LayoutLine` objects (`markdown_to_layout_lines`) so downstream sectioning and GLiNER extraction work uniformly across PDFs and images.

---

## Contrastive Bi-Encoder Fine-Tuning (`ash-myth/resumeiq-bge-small-v1`)

Fine-tuned from `BAAI/bge-small-en-v1.5` on Kaggle **2×T4 GPUs** via `torchrun` DDP using `MultipleNegativesRankingLoss` over **3,217 contrastive triplets** (including same-JD hard negatives and requirement-to-evidence chunks) curated from `cnamuangtoun/resume-job-description-fit` (`facehuggerapoorv/resume-jd-match`) and `netsol/resume-score-details` (`training/train_biencoder.py`):

| Held-Out Evaluation Metric | Base `bge-small-en-v1.5` | Fine-Tuned `ash-myth/resumeiq-bge-small-v1` |
| :--- | :---: | :---: |
| Binary Fit ROC-AUC (`1,315` test pairs) | 0.5384 | **0.7047** (+0.1663) |
| Binary Fit PR-AUC (`1,315` test pairs) | 0.3714 | **0.5173** (+0.1459) |
| Good vs. No-Fit Cosine Separation Margin | 0.0090 | **0.1003** (11.1x) |
| Simulated Cross-Domain Ranking NDCG@5 | 0.5149 | **0.6072** (+0.0923) |
| Simulated Cross-Domain Ranking MRR | 0.4665 | **0.5235** (+0.0570) |
| Netsol Continuous Score Spearman rho (`153` pairs) | -0.1334 | **-0.0144** (+0.1190) |

---

## Local Corpus Benchmark (NVIDIA RTX 3050 4GB VRAM, FP16)

Evaluated on the 7-resume multi-domain sample corpus (`data/sample_resumes/`, spanning Data Science/NLP, Full-Stack Web, Mechanical Design CAD/FEA, Guided Analyst, and Non-Tech across 3 graded role queries):

- **Peak CUDA VRAM**: `1068.8 MB`
- **Extraction Accuracy**: Name Exact `7/7` | Email Exact `7/7` | University GPA MAE `0.000` | Internship Duration MAE `0.00` months

| Strategy | NDCG@3 | NDCG@5 | MRR | Precision@3 | Spearman rho | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF Baseline | 0.9161 | 0.9190 | 0.8333 | 0.4444 | 0.7857 | 8.2 ms |
| BM25+ (Proof-Weighted) | 0.9780 | 0.9788 | 1.0000 | 0.4444 | 0.7500 | 2.2 ms |
| Bullet MaxSim (`ash-myth/resumeiq-bge-small-v1`) | 0.9575 | 0.9593 | 1.0000 | 0.4444 | 0.6667 | 65.5 ms |
| **Hybrid + Multi-Passage Reranker** | **1.0000** | **0.9983** | **1.0000** | **0.4444** | **0.7738** | **567.1 ms** |

---

## Project Layout

```
├── app.py                              # Thin Streamlit entry point
├── pyproject.toml                      # Package metadata, ruff & pytest config
├── requirements.txt
├── .env.example                        # Environment variable template
├── .github/workflows/keepalive.yml     # Playwright keep-alive cron for Streamlit Cloud
├── scripts/keep_alive.py               # Headless Chromium session & wake-up script
├── data/
│   ├── sample_resumes/                 # Self-contained multi-domain demo & benchmark corpus (7 resumes)
│   ├── fine_tune_metrics.json          # Before/after contrastive fine-tuning evaluation metrics
│   └── benchmark_results.json          # Latest local 4-strategy IR ablation snapshot
├── training/
│   ├── train_biencoder.py              # Kaggle 2xT4 DDP contrastive fine-tuning script
│   ├── publish_hf.py                   # Local Hugging Face Hub uploader + model card generator
│   └── kaggle_kernel/                  # Kaggle CLI kernel configuration
├── src/resumeiq/
│   ├── config.py                       # pydantic-settings config, device auto-routing & model defaults
│   ├── logging_utils.py                # Structured pipeline logger & Streamlit run log capture
│   ├── schemas.py                      # Strict Pydantic v2 domain-agnostic data contracts
│   ├── llm/                            # OpenAI-compatible NIM/Groq/custom client with 429 retry
│   ├── ingestion/                      # PyMuPDF spatial parser, NVIDIA NIM Vision-OCR, DOCX/TXT, cleaner
│   ├── extraction/                     # GLiNER open-vocab extractor, sectioner, academics, experience, LLM-Rubric
│   ├── retrieval/                      # GLiNER JD analyzer, BM25+, Bullet MaxSim, Multi-Passage Cross-Encoder
│   ├── scoring/                        # Domain-agnostic recruiter-calibrated RRF ranker & attribution
│   ├── api/                            # FastAPI REST backend
│   ├── ui/                             # Modular views, Plotly interpretability charts, CSS
│   └── eval/                           # NDCG/MRR/Spearman metrics, ground truth, CLI benchmark
└── tests/                              # Unit & cross-domain integration tests (incl. OCR & keep-alive)
```

---

## Setup & Usage

```bash
python -m venv .venv
.venv\Scripts\activate      # or: source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env        # set NVIDIA_API_KEY (Vision-OCR / NIM judge), GROQ_API_KEY, HF_TOKEN
```

### Run Streamlit Console
```bash
streamlit run app.py
```

### Run FastAPI Service
```bash
uvicorn resumeiq.api.main:app --host 0.0.0.0 --port 8000
```

### Run Tests, Linter, & Offline Benchmark
```bash
pytest -v
ruff check src tests scripts
python -m resumeiq.eval.benchmark --json-out data/benchmark_results.json
```
