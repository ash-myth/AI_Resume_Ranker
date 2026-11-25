from __future__ import annotations

import re
from datetime import datetime

from resumeiq.schemas import EvidenceBullet, ExperienceEntry, ProjectEntry, RecruiterSignals

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_PRESENT = {"present", "current", "now", "till date", "to date", "ongoing", "currently"}

_DATE_TOK = (
    r"((?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{4})"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r"|\d{1,2}/\d{4}"
    r"|\d{4}[-/]\d{1,2}"
    r"|present|current|now|till\s+date|to\s+date|ongoing)"
)
_NAMED_RANGE_RE = re.compile(_DATE_TOK + r"\s*(?:-|to|–|—|until|through)\s*" + _DATE_TOK, re.I)
_YEAR_RANGE_RE = re.compile(r"\b(\d{4})\s*(?:-|to|–|—)\s*(\d{4}|present|current|now|ongoing)\b", re.I)
_INTERN_RE = re.compile(r"\b(?:intern|internship|trainee|apprentice|summer\s+training)\b", re.I)
_GUIDED_TRAINING_RE = re.compile(
    r"\b(?:skillsbuild|csrbox|forage|job\s+simulation|virtual\s+internship|internshala|coursera|udemy|eduskills|aicte)\b",
    re.I,
)
_EDU_CONTEXT_RE = re.compile(
    r"\b(?:b\.?tech|b\.?e\.?|bachelor|master|m\.?tech|school|class\s+[vxil]+|college|university|icse|cbse|cgpa|sgpa|gpa|semester|percentile)\b",
    re.I,
)

# Domain-agnostic structural pattern for measurable outcomes, scales, deltas, and tolerances
_QUANTIFIED_IMPACT_RE = re.compile(
    r"(?:"
    r"\b\d+(?:\.\d+)?%"
    r"|[$₹€£]\s*\d+(?:\.\d+)?[kKmMbB]?"
    r"|\b\d+(?:\.\d+)?x\b"
    r"|±\s*\d+(?:\.\d+)?\s*[a-zA-Z%]*"
    r"|\b\d[\d,]*\+?\s*(?:users|customers|clients|records|samples|documents|pdfs|chunks|sessions|patients|units|minutes|mins|hours|hrs|ms|seconds|sec|days|months|requests|services|modules|teams|students)\b"
    r"|\b(?:R[²2]|MAE|RMSE|F1|AUC|Hit@\d+|p95|SLO|SLA|MTTR|ROI|ARR|NPS)\s*[:=\s]?\s*\d+(?:\.\d+)?"
    r")",
    re.I,
)


def _parse_ym(token: str) -> tuple[int, int] | None:
    tok = token.lower().strip()
    now = datetime.today()
    if tok in _PRESENT:
        return now.year, now.month

    m = re.match(r"([a-z]{3,9})\.?\s+(\d{4})$", tok)
    if m and m.group(1) in _MONTHS:
        return int(m.group(2)), _MONTHS[m.group(1)]

    m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})$", tok)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        month = b if 1 <= b <= 12 else a
        if 1 <= month <= 12:
            return y, month

    m = re.match(r"(\d{1,2})/(\d{4})$", tok)
    if m:
        month, y = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return y, month

    m = re.match(r"(\d{4})[-/](\d{1,2})$", tok)
    if m:
        y, month = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return y, month

    return None


def merge_month_intervals(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    merged: list[list[int]] = []
    for s, e in ordered:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    return sum(e - s for s, e in merged)


def _extract_projects(proj_text: str) -> tuple[list[ProjectEntry], float]:
    projects: list[ProjectEntry] = []
    if not proj_text.strip():
        return projects, 0.0

    current_proj: ProjectEntry | None = None
    for ln in proj_text.splitlines():
        s = ln.strip()
        if not s:
            continue
        is_bullet = s.startswith(("•", "-", "*", "–", "−"))
        is_link_badge = bool(re.fullmatch(r"(?:\[[^\]]+\]\s*)+", s))
        if is_link_badge and current_proj is not None:
            if re.search(r"live|demo|deployed|hosted", s, re.I):
                current_proj.has_live_deployment = True
            continue
        is_tech_line = (
            current_proj is not None
            and not current_proj.highlights
            and not current_proj.tech_stack
            and ("," in s)
            and not s.endswith(".")
            and len(s.split()) <= 14
        )
        is_wrapped_prose = s[0].islower() or s.endswith(".")
        has_project_marker = bool(re.search(r"\||—|\s-\s|\[github\]|\[live\]", s, re.I))
        starts_new_title = (
            not is_bullet
            and not is_tech_line
            and (has_project_marker or (not is_wrapped_prose and len(s.split()) <= 11))
        )

        if starts_new_title:
            if current_proj:
                projects.append(current_proj)
            title_clean = re.sub(r"\[(?:github(?:\s+link)?|live(?:\s+demo)?|link)\]", "", s, flags=re.I).strip()
            title_part = re.sub(r"\s+[W🔗]$", "", title_clean.split("|")[0].strip()).strip()
            tech_part = [t.strip() for t in title_clean.split("|")[1].split(",")] if "|" in title_clean else []
            current_proj = ProjectEntry(
                title=title_part[:110],
                tech_stack=[t for t in tech_part if t],
                has_quantified_impact=bool(_QUANTIFIED_IMPACT_RE.search(s)),
                has_live_deployment=bool(re.search(r"\[live|live demo|deployed|production|hosted", s, re.I)),
            )
        elif current_proj:
            if is_tech_line:
                current_proj.tech_stack.extend(t.strip() for t in s.split(",") if t.strip())
            else:
                current_proj.highlights.append(s.lstrip("•-*–− ").strip())
            if _QUANTIFIED_IMPACT_RE.search(s):
                current_proj.has_quantified_impact = True
            if re.search(r"\[live\]|deployed|production|hosted", s, re.I):
                current_proj.has_live_deployment = True

    if current_proj:
        projects.append(current_proj)

    if not projects:
        return projects, 0.0

    base_proj = min(len(projects) / 2.5, 1.0)
    impact_bonus = min(sum(1 for p in projects if p.has_quantified_impact) * 0.15, 0.30)
    deploy_bonus = min(sum(1 for p in projects if p.has_live_deployment) * 0.10, 0.20)
    depth = round(min(base_proj * 0.55 + impact_bonus + deploy_bonus, 1.0), 3)
    return projects, depth


def _build_evidence_bullets(
    sections: dict[str, str],
    projects: list[ProjectEntry],
    work_entries: list[ExperienceEntry],
    intern_entries: list[ExperienceEntry],
) -> list[EvidenceBullet]:
    """Build atomic evidence units weighted to discount summary fluff vs work/project proof."""
    bullets: list[EvidenceBullet] = []

    def _add_bullet(text: str, sec: str, base_wt: float) -> None:
        clean = text.strip().lstrip("•-*–− ").strip()
        if len(clean) < 18:
            return
        bullets.append(
            EvidenceBullet(
                text=clean[:450],
                section=sec,
                weight=base_wt,
                has_metric=bool(_QUANTIFIED_IMPACT_RE.search(clean)),
            )
        )

    for entry in work_entries + intern_entries:
        sec_tag = "internships" if entry.is_internship else "experience"
        wt = 0.45 if entry.experience_tier == "guided_training" else 1.0
        header = f"{entry.title}: {' '.join(entry.highlights[:2])}".strip()
        if header:
            _add_bullet(header, sec_tag, wt)
        for h in entry.highlights:
            _add_bullet(h, sec_tag, wt)

    if not any(b.section in {"experience", "internships"} for b in bullets):
        for sec in ("experience", "internships"):
            for ln in sections.get(sec, "").splitlines():
                _add_bullet(ln, sec, 0.85)

    for p in projects:
        stack_str = f" ({', '.join(p.tech_stack)})" if p.tech_stack else ""
        if p.highlights:
            _add_bullet(f"{p.title}{stack_str} — {p.highlights[0]}", "projects", 1.0)
            for h in p.highlights[1:]:
                _add_bullet(f"{p.title}: {h}", "projects", 1.0)
        else:
            _add_bullet(f"{p.title}{stack_str}", "projects", 0.85)

    for ln in sections.get("certifications", "").splitlines():
        _add_bullet(ln, "certifications", 0.70)

    if sections.get("summary"):
        _add_bullet(sections["summary"], "summary", 0.15)

    return bullets


def extract_experience_and_projects(
    sections: dict[str, str],
    full_text: str,
) -> tuple[
    list[ExperienceEntry],
    list[ExperienceEntry],
    int,
    int,
    list[ProjectEntry],
    float,
    list[EvidenceBullet],
    RecruiterSignals,
    float,
]:
    """Extract separated production/guided experience, projects, bullets, and universal impact signals."""
    now_year = datetime.today().year
    now_month = datetime.today().month

    work_entries: list[ExperienceEntry] = []
    intern_entries: list[ExperienceEntry] = []
    work_intervals: list[tuple[int, int]] = []
    intern_prod_intervals: list[tuple[int, int]] = []
    intern_guided_intervals: list[tuple[int, int]] = []
    seen_years: list[int] = []

    exp_blocks: list[tuple[str, bool]] = []
    if sections.get("experience"):
        exp_blocks.append((sections["experience"], False))
    if sections.get("internships"):
        exp_blocks.append((sections["internships"], True))
    if not exp_blocks:
        excluded_chunks = {
            ln.strip()
            for sec_name in ("education", "projects", "certifications", "skills", "achievements")
            for ln in sections.get(sec_name, "").splitlines()
            if ln.strip()
        }
        filtered_lines = [ln for ln in full_text.splitlines() if ln.strip() and ln.strip() not in excluded_chunks]
        if filtered_lines:
            exp_blocks.append(("\n".join(filtered_lines), False))

    for block_text, section_is_intern in exp_blocks:
        lines = [ln.strip() for ln in block_text.splitlines() if ln.strip()]
        active_entry: ExperienceEntry | None = None

        for idx, line in enumerate(lines):
            ctx = " ".join(lines[max(0, idx - 1): min(len(lines), idx + 3)])
            prev_ctx = " ".join(lines[max(0, idx - 2): idx + 1])
            is_bullet = line.startswith(("•", "-", "*", "–", "−"))
            if is_bullet and active_entry is not None:
                active_entry.highlights.append(line.lstrip("•-*–− ").strip())
                continue

            if (_EDU_CONTEXT_RE.search(line) or _EDU_CONTEXT_RE.search(prev_ctx)) and not _INTERN_RE.search(line):
                continue

            matched_spans: list[tuple[int, int]] = []
            is_intern = section_is_intern or bool(_INTERN_RE.search(ctx))
            is_guided = bool(_GUIDED_TRAINING_RE.search(ctx))
            tier = "guided_training" if is_guided else "production"

            role_created = False
            for m in _NAMED_RANGE_RE.finditer(line):
                start_ym = _parse_ym(m.group(1))
                end_ym = _parse_ym(m.group(2))
                if not start_ym or not end_ym:
                    continue
                if end_ym[0] > now_year and m.group(2).lower() not in _PRESENT:
                    continue

                abs_s = start_ym[0] * 12 + start_ym[1]
                abs_e = end_ym[0] * 12 + end_ym[1]
                span = (abs_e - abs_s) + 1
                if not (1 <= span <= 480):
                    continue

                matched_spans.append((m.start(), m.end()))
                seen_years.append(end_ym[0])
                title_part = _NAMED_RANGE_RE.sub("", line).strip(" |-–—") or line[:90]
                org_part = lines[idx + 1] if (idx + 1 < len(lines) and not lines[idx + 1].startswith(("•", "-", "*", "–", "−"))) else ""
                active_entry = ExperienceEntry(
                    title=title_part[:90],
                    organization=org_part[:80],
                    is_internship=is_intern,
                    experience_tier=tier,  # type: ignore[arg-type]
                    start_ym=f"{start_ym[0]:04d}-{start_ym[1]:02d}",
                    end_ym=f"{end_ym[0]:04d}-{end_ym[1]:02d}",
                    duration_months=span,
                )
                role_created = True
                if is_intern:
                    intern_entries.append(active_entry)
                    (intern_guided_intervals if is_guided else intern_prod_intervals).append((abs_s, abs_e + 1))
                else:
                    work_entries.append(active_entry)
                    work_intervals.append((abs_s, abs_e + 1))

            for m in _YEAR_RANGE_RE.finditer(line):
                if any(ns <= m.start() and m.end() <= ne for ns, ne in matched_spans):
                    continue
                # Skip parenthetical year references in prose (e.g. "dataset (2021-2022)") and grade rows
                if m.start() > 0 and line[m.start() - 1] == "(":
                    continue
                if re.search(r"\d+(?:\.\d+)?\s*%", line):
                    continue
                sy = int(m.group(1))
                end_tok = m.group(2).lower()
                if end_tok in _PRESENT:
                    ey, em = now_year, now_month
                else:
                    ey, em = int(end_tok), 12
                if ey > now_year or ey < sy or (ey - sy) > 40:
                    continue

                abs_s = sy * 12 + 1
                abs_e = ey * 12 + em
                span = (abs_e - abs_s) + 1
                seen_years.append(ey)
                title_part = _YEAR_RANGE_RE.sub("", line).strip(" |-–—") or line[:90]
                active_entry = ExperienceEntry(
                    title=title_part[:90],
                    is_internship=is_intern,
                    experience_tier=tier,  # type: ignore[arg-type]
                    start_ym=f"{sy:04d}-01",
                    end_ym=f"{ey:04d}-{em:02d}",
                    duration_months=span,
                )
                role_created = True
                if is_intern:
                    intern_entries.append(active_entry)
                    (intern_guided_intervals if is_guided else intern_prod_intervals).append((abs_s, abs_e + 1))
                else:
                    work_entries.append(active_entry)
                    work_intervals.append((abs_s, abs_e + 1))

            if not role_created and active_entry is not None and not line.startswith(("•", "-", "*", "–", "−")):
                if line != active_entry.organization and (line[0].islower() or len(line.split()) > 6):
                    active_entry.highlights.append(line)

    ft_months = merge_month_intervals(work_intervals)
    auth_intern_months = merge_month_intervals(intern_prod_intervals)
    guided_intern_months = merge_month_intervals(intern_guided_intervals)
    total_intern_months = merge_month_intervals(intern_prod_intervals + intern_guided_intervals)

    if ft_months == 0:
        m_exp = re.search(
            r"(?:over\s+)?(\d+(?:\.\d+)?)\s*\+?\s*years?\s+(?:of\s+)?(?:work\s+|professional\s+|industry\s+)?experience",
            full_text,
            re.I,
        )
        if m_exp:
            yrs = float(m_exp.group(1))
            if 0.5 <= yrs <= 40.0:
                ft_months = int(round(yrs * 12))

    projects, project_depth = _extract_projects(sections.get("projects", ""))
    evidence_bullets = _build_evidence_bullets(sections, projects, work_entries, intern_entries)

    substantive_bullets = [b for b in evidence_bullets if b.section in {"experience", "internships", "projects"}]
    metric_bullets = sum(1 for b in substantive_bullets if b.has_metric)
    # Domain-agnostic impact density across concrete work & project bullets
    quantified_impact = round(min((metric_bullets / 5.0) * 0.70 + (min(len(substantive_bullets), 10) / 10.0) * 0.30, 1.0), 3) if substantive_bullets else 0.0
    evidence_ratio = round(min(len(substantive_bullets) / 8.0, 1.0), 3)

    signals = RecruiterSignals(
        quantified_impact_score=quantified_impact,
        evidence_bullet_ratio=evidence_ratio,
        authentic_internship_months=auth_intern_months,
        guided_training_months=guided_intern_months,
        substantive_bullets_count=len(substantive_bullets),
    )

    if not seen_years:
        seen_years = [int(y) for y in re.findall(r"\b(20\d{2})\b", full_text) if 2014 <= int(y) <= now_year]
    if seen_years:
        gap = now_year - max(seen_years)
        recency = 1.0 if gap <= 0 else (0.92 if gap == 1 else (0.80 if gap == 2 else (0.65 if gap <= 4 else 0.45)))
    else:
        recency = 0.70

    return (
        work_entries,
        intern_entries,
        ft_months,
        total_intern_months,
        projects,
        project_depth,
        evidence_bullets,
        signals,
        recency,
    )
