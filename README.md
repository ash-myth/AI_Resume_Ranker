# ResumeIQ — Domain-Agnostic Resume Intelligence & Hybrid Neural Ranking Engine

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.4-EE4C2C.svg)](https://pytorch.org/)
[![Hugging Face Bi-Encoder](https://img.shields.io/badge/HF%20Bi--Encoder-resumeiq--bge--small--v2-FFD21E.svg)](https://huggingface.co/ash-myth/resumeiq-bge-small-v2)
[![Hugging Face Reranker](https://img.shields.io/badge/HF%20Reranker-resumeiq--reranker--v1-FFD21E.svg)](https://huggingface.co/ash-myth/resumeiq-reranker-v1)
[![Hugging Face CPU Reranker](https://img.shields.io/badge/HF%20CPU%20Reranker-resumeiq--minilm--reranker--v1-FFD21E.svg)](https://huggingface.co/ash-myth/resumeiq-minilm-reranker-v1)
[![Hugging Face Qwen Reranker](https://img.shields.io/badge/HF%20LLM%20Reranker-resumeiq--qwen2.5--3b--reranker-FFD21E.svg)](https://huggingface.co/ash-myth/resumeiq-qwen2.5-3b-reranker)
[![Tests](https://img.shields.io/badge/Pytest-34%20Passing-brightgreen.svg)]()

**ResumeIQ** is a domain-agnostic document intelligence and two-stage hybrid Information Retrieval (IR) engine for resume parsing and candidate ranking across arbitrary industries (Engineering, Cloud/DevOps, Data Science, Mechanical CAD/FEA, Finance, Operations). It combines **hybrid deterministic + Vision-LLM ingestion** (`PyMuPDF` spatial layout reconstruction + `NVIDIA NIM` Vision-OCR for scanned PDFs and resume images), zero-shot open-vocabulary competency extraction (`GLiNER`), **custom fine-tuned Stage-1 Bi-Encoder (`ash-myth/resumeiq-bge-small-v2`) + Stage-2 Cross-Encoder (`ash-myth/resumeiq-reranker-v1`)**, **SHA-256 cached vector retrieval**, a **calibrated additive meta-ranker**, and a **counterfactual fairness & robustness audit** behind FastAPI and Streamlit.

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

## v4.0 Multi-Stage Neural IR Progression (Leak-Free Held-Out Splits)

Evaluated identically across **1,315 binary test pairs**, **1,759 3-class ordinal pairs** (`Good` / `Potential` / `No Fit`), **153 continuous `netsol/resume-score-details` pairs**, and **100 `1v15` BM25-hard ranking pools** — with strict SHA-256 exact-pair deduplication (**243 leaked `netsol` duplicates removed**, `0` train/val JD overlap, `0` train/test pair overlap).

All custom checkpoints trained on Kaggle **2×T4 GPUs** (`training/train_v4_kaggle.py`):
- **`ash-myth/resumeiq-bge-small-v2`** — `BAAI/bge-small-en-v1.5` fine-tuned via `MultipleNegativesRankingLoss` over **5,549 mined hard triplets** (same-JD `No Fit`, `Potential Fit`, BM25+ lexical, and dense ANCE distractors + clause-to-evidence chunks).
- **`ash-myth/resumeiq-reranker-v1`** — `BAAI/bge-reranker-base` fine-tuned over **7,113 graded & hard pairs** with class-weighted `BCEWithLogitsLoss` + batch-wise **RankNet pairwise loss** (`0.20`), Platt-calibrated on held-out val (`temperature=2.7998`, `bias=-0.5253`).

| Model / Strategy | Binary ROC-AUC (`1,315`) | PR-AUC | ECE (↓) | 3-Class ρ (`1,759`) | Hard `1v15` NDCG@5 | Netsol ρ (`153`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ms-marco-MiniLM-L-6-v2` *(base CPU)* | `0.4944` | `0.3434` | `0.0539` | `0.0118` | `0.0914` | `0.0218` |
| `BAAI/bge-reranker-base` *(base CUDA)* | `0.5366` | `0.4011` | `0.6517` | `0.0573` | `0.1279` | `-0.2135` |
| `BAAI/bge-small-en-v1.5` *(base)* | `0.5384` | `0.3714` | `0.1368` | `0.0945` | `0.1473` | `-0.1334` |
| `resumeiq-bge-small-v1` *(v3.0 MNRL)* | `0.7047` | `0.5173` | `0.1047` | `0.3242` | `0.1945` | `-0.0143` |
| **`resumeiq-bge-small-v2`** *(v4.0 hard-neg)* | **`0.7137`** | **`0.5498`** | **`0.0612`** | **`0.3374`** | **`0.2555`** (+31.4%) | `-0.0111` |
| **`resumeiq-minilm-reranker-v1`** *(22.7M CPU distilled)* | **`0.7210`** | **`0.5304`** | **`0.0747`** | **`0.3514`** | **`0.2436`** (2.7×) | **`+0.7002`** |
| **`resumeiq-reranker-v1`** *(v4.0 fine-tuned)* | **`0.7437`** | **`0.5944`** | **`0.0440`** | **`0.3863`** | **`0.3985`** (3.1×) | **`+0.5335`** |
| **Hybrid Blend (`0.45 CE-v1 + 0.55 Bi-v2`)** | **`0.7498`** | `0.5906` | `0.1052` | **`0.3944`** | — | `0.1206` |
| **`resumeiq-qwen2.5-3b-reranker`** *(v4.1 QLoRA, 1024 tok)* | **`0.8189`** | **`0.6801`** | **`0.0527`** | **`0.5057`** | `0.2437` | **`+0.7570`** |
| **v4.1 `neural_simplex_blend`** *(Qwen + Bi-v2 + CE-v1)* | **`0.8214`** | **`0.6837`** | `0.0631` | **`0.5089`** | — | **`+0.7657`** |

> **Why Qwen2.5-3B jumped `+0.0691` ROC-AUC over v4.0:** A truncation audit revealed a median document length of **2,032 tokens** (`p90 = 3,170`) — meaning **99.9%** of pairs were truncated at 512 tokens. Fine-tuning `Qwen/Qwen2.5-3B-Instruct` via 4-bit NF4 QLoRA (`max_length=1024`, `r=16, alpha=32`, graded BCE + RankNet `0.25`) lifted `Good > No Fit` pairwise accuracy to **`84.25%`**, overall ordinal pairwise accuracy to **`74.25%`**, and `multimodal_ridge_compact` `netsol` correlation to **`+0.8051`** (`ECE 0.0439`). Production Streamlit Cloud stays lightweight using the distilled 22.7M CPU student (`resumeiq-minilm-reranker-v1`, **`+0.7002` Netsol ρ**).

### Meta-Ranker Comparison (`GroupKFold` OOF → Held-Out Test)
We benchmarked a non-linear tree ranker against pure linear calibrators so production stays **Python 3.14 Streamlit-safe** and **100% additively explainable**:

| Meta-Ranker | Test ROC-AUC | PR-AUC | 3-Class ρ | Kendall τ | Netsol ρ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `oof_lightgbm_ranker` *(LGBMRanker)* | `0.6995` | `0.5169` | `0.3240` | `0.2517` | `0.3889` |
| `oof_logistic_stacker` | `0.7126` | `0.5251` | `0.3455` | `0.2668` | `0.1497` |
| `oof_ridge_stacker` | `0.7142` | `0.5218` | `0.3473` | `0.2678` | `0.0492` |
| **`weighted_blend_ce_bi_bm25` *(shipped)*** | **`0.7498`** | **`0.5906`** | **`0.3944`** | **`0.3064`** | `0.1206` |

### Responsible AI: Fairness & Robustness Audit (`data/fairness_audit.json`)
- **Demographic Name / Email / Pronoun Swap Invariance** (`Arjun Mehta` ↔ `Priya Nair` ↔ `Alex Rivera` ↔ `David Kim`): **PASS** (`max |Δscore| = 0.0000`, `0` rank flips)
- **Keyword-Stuffing Attack Resistance** (15 unverified JD skills dumped into `SKILLS`): **PASS** (`weak_stuffed=0.6204` vs proven `arjun=0.8671`, capped below `0.45×` proof ceiling)
- **Guided-Training Spoofing Check** (`SkillsBuild` / `Forage` / `Coursera`): **PASS** (`0` misclassified, `0` authentic months credited)
- **Formatting / Casing Noise Robustness**: **PASS** (`Spearman ρ = 1.0000`)

### SHA-256 `EmbeddingCache` Scaling (`data/scaling_benchmark.json`, CUDA)
| Pool Size | Cold Stage-1 | Warm Cached | Speedup | Cache RAM |
| :---: | :---: | :---: | :---: | :---: |
| `N = 10` | `74.0 ms` | **`4.1 ms`** | **`17.9×`** | `0.09 MB` |
| `N = 50` | `135.9 ms` | **`16.9 ms`** | **`8.1×`** | `0.15 MB` |
| `N = 100` | `191.4 ms` | **`29.4 ms`** | **`6.5×`** | `0.23 MB` |
| `N = 250` | `412.6 ms` | **`65.0 ms`** | **`6.4×`** | `0.45 MB` |

---

## Local Corpus Benchmark (NVIDIA RTX 3050 4GB VRAM, FP16)

Evaluated on the 7-resume multi-domain sample corpus (`data/sample_resumes/`, spanning Data Science/NLP, Full-Stack Web, Mechanical Design CAD/FEA, Guided Analyst, and Non-Tech across 3 graded role queries):

- **Peak CUDA VRAM**: `1062.0 MB`
- **Extraction Accuracy**: Name Exact `7/7` | Email Exact `7/7` | University GPA MAE `0.000` | Internship Duration MAE `0.00` months

| Strategy | NDCG@3 | NDCG@5 | MRR | Precision@3 | Spearman rho | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF Baseline | 0.9161 | 0.9190 | 0.8333 | 0.4444 | 0.7857 | 16.7 ms |
| BM25+ (Proof-Weighted) | 0.9780 | 0.9788 | 1.0000 | 0.4444 | 0.7500 | 5.3 ms |
| Bullet MaxSim (`ash-myth/resumeiq-bge-small-v2`) | 0.8956 | 0.8967 | 0.8333 | 0.4444 | 0.5000 | 69.2 ms |
| **Hybrid + Multi-Passage Reranker (`v4.0`)** | **1.0000** | **0.9983** | **1.0000** | **0.4444** | **0.8214** | **382.6 ms** |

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
