from __future__ import annotations

from resumeiq.eval.fairness import FairnessAuditReport, run_fairness_audit


def test_fairness_audit_all_checks_pass():
    report = run_fairness_audit(use_cross_encoder=False)
    assert isinstance(report, FairnessAuditReport)
    assert len(report.checks) == 4
    failed = [c for c in report.checks if not c.passed]
    assert not failed, f"Fairness checks failed: {failed}"
    assert report.overall_passed is True
