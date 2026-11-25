from __future__ import annotations

from pydantic import BaseModel


class ResumeGroundTruth(BaseModel):
    filename: str
    candidate_name: str
    email: str | None
    highest_education: str
    university_gpa: float | None
    internship_months: int


class BenchmarkQuery(BaseModel):
    query_id: str
    title: str
    jd_text: str
    relevance: dict[str, float]


SAMPLE_CORPUS_GROUND_TRUTH: dict[str, ResumeGroundTruth] = {
    "01_arjun_mehta_ml_nlp.txt": ResumeGroundTruth(
        filename="01_arjun_mehta_ml_nlp.txt",
        candidate_name="Arjun Mehta",
        email="arjun.mehta@example.dev",
        highest_education="Bachelors",
        university_gpa=8.92,
        internship_months=8,
    ),
    "02_neha_kulkarni_ds.txt": ResumeGroundTruth(
        filename="02_neha_kulkarni_ds.txt",
        candidate_name="Neha Kulkarni",
        email="neha.kulkarni@example.dev",
        highest_education="Bachelors",
        university_gpa=8.61,
        internship_months=7,
    ),
    "03_rohan_verma_guided_analyst.txt": ResumeGroundTruth(
        filename="03_rohan_verma_guided_analyst.txt",
        candidate_name="Rohan Verma",
        email="rohan.verma@example.dev",
        highest_education="Bachelors",
        university_gpa=None,
        internship_months=3,
    ),
    "04_kabir_das_fullstack.txt": ResumeGroundTruth(
        filename="04_kabir_das_fullstack.txt",
        candidate_name="Kabir Das",
        email="kabir.das@example.dev",
        highest_education="Bachelors",
        university_gpa=7.85,
        internship_months=2,
    ),
    "05_tanya_singh_fresher.txt": ResumeGroundTruth(
        filename="05_tanya_singh_fresher.txt",
        candidate_name="Tanya Singh",
        email="tanya.singh@example.dev",
        highest_education="Bachelors",
        university_gpa=7.45,
        internship_months=5,
    ),
    "06_vikram_nair_non_tech.txt": ResumeGroundTruth(
        filename="06_vikram_nair_non_tech.txt",
        candidate_name="Vikram Nair",
        email="vikram.nair@example.dev",
        highest_education="Bachelors",
        university_gpa=8.67,
        internship_months=0,
    ),
    "07_meera_iyer_mechanical.txt": ResumeGroundTruth(
        filename="07_meera_iyer_mechanical.txt",
        candidate_name="Meera Iyer",
        email="meera.iyer@mechdesign.in",
        highest_education="Bachelors",
        university_gpa=8.72,
        internship_months=6,
    ),
}

BENCHMARK_QUERIES: list[BenchmarkQuery] = [
    BenchmarkQuery(
        query_id="ds_ml_intern",
        title="Data Science & Applied ML Intern",
        jd_text=(
            "We are hiring a Data Science & Machine Learning Intern. "
            "Required skills: Python, Pandas, NumPy, Scikit-learn, SQL, Statistics, Probability, "
            "Classification, Regression, EDA, Model Evaluation, Matplotlib, Seaborn, Power BI. "
            "Preferred: PyTorch, TensorFlow, NLP, HuggingFace, FastAPI, Docker, RAG, FAISS."
        ),
        relevance={
            "01_arjun_mehta_ml_nlp.txt": 3.0,
            "02_neha_kulkarni_ds.txt": 3.0,
            "03_rohan_verma_guided_analyst.txt": 1.0,
            "05_tanya_singh_fresher.txt": 1.0,
            "04_kabir_das_fullstack.txt": 0.0,
            "06_vikram_nair_non_tech.txt": 0.0,
            "07_meera_iyer_mechanical.txt": 0.0,
        },
    ),
    BenchmarkQuery(
        query_id="web_fullstack_intern",
        title="Full-Stack Web Development Intern",
        jd_text=(
            "Looking for a Web Development Intern proficient in React, Angular, Node.js, TypeScript, "
            "JavaScript, HTML, CSS, MongoDB, MySQL, PostgreSQL, and REST API backend development. "
            "Nice to have: Docker, Next.js, FastAPI, Git."
        ),
        relevance={
            "04_kabir_das_fullstack.txt": 3.0,
            "02_neha_kulkarni_ds.txt": 1.0,
            "01_arjun_mehta_ml_nlp.txt": 1.0,
            "03_rohan_verma_guided_analyst.txt": 1.0,
            "05_tanya_singh_fresher.txt": 0.0,
            "06_vikram_nair_non_tech.txt": 0.0,
            "07_meera_iyer_mechanical.txt": 0.0,
        },
    ),
    BenchmarkQuery(
        query_id="mechanical_design_intern",
        title="Mechanical Design & FEA Intern",
        jd_text=(
            "Hiring a Mechanical Design Intern with hands-on CAD and simulation skills. "
            "Required: SolidWorks, ANSYS Workbench, GD&T, ASME Y14.5, FEA, AutoCAD, DFMEA. "
            "Preferred: CATIA V5, ANSYS Fluent, Six Sigma, MATLAB, CFD."
        ),
        relevance={
            "07_meera_iyer_mechanical.txt": 3.0,
            "01_arjun_mehta_ml_nlp.txt": 0.0,
            "02_neha_kulkarni_ds.txt": 0.0,
            "03_rohan_verma_guided_analyst.txt": 0.0,
            "04_kabir_das_fullstack.txt": 0.0,
            "05_tanya_singh_fresher.txt": 0.0,
            "06_vikram_nair_non_tech.txt": 0.0,
        },
    ),
]
