from __future__ import annotations

from fastapi.testclient import TestClient

from resumeiq.api.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "gliner" in body["gliner_model"].lower()


def test_parse_and_rank_endpoints():
    txt_bytes = (
        b"Priya Nair\npriya.nair@example.com\n"
        b"EDUCATION\nB.Tech Computer Science, CGPA: 8.9/10\n"
        b"SKILLS\nPython, FastAPI, PostgreSQL, Docker\n"
        b"EXPERIENCE\nBackend Intern May 2024 - Aug 2024\nBuilt REST APIs with FastAPI and Docker."
    )
    parse_resp = client.post(
        "/api/v1/parse",
        files={"file": ("priya.txt", txt_bytes, "text/plain")},
        data={"use_ner": "false"},
    )
    assert parse_resp.status_code == 200
    parsed = parse_resp.json()
    assert parsed["candidate_name"] == "Priya Nair"
    assert parsed["internship_months"] == 4

    rank_resp = client.post(
        "/api/v1/rank",
        files=[("files", ("priya.txt", txt_bytes, "text/plain"))],
        data={
            "job_description": "Backend Intern requiring Python, FastAPI, Docker.",
            "use_cross_encoder": "false",
        },
    )
    assert rank_resp.status_code == 200
    ranked = rank_resp.json()
    assert len(ranked["evaluations"]) == 1
    assert ranked["evaluations"][0]["parsed_resume"]["candidate_name"] == "Priya Nair"
