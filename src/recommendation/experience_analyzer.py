
"""
CareerIntel - Experience Requirement Analyzer

Extracts experience requirements from job qualifications
and identifies potential early-career opportunities.
"""

from __future__ import annotations

import math
import re


EXPERIENCE_PATTERN = re.compile(
    r"\b(\d{1,2})"
    r"(?:\s*[-–—]\s*\d{1,2}|\s+to\s+\d{1,2})?"
    r"\s*\+?\s*(?:years?|yrs?)\b"
    r"(?:\s+of)?"
    r"(?:\s+[a-zA-Z][a-zA-Z/-]*){0,6}"
    r"\s+experience\b"
    r"|"
    r"\b(\d{1,2})"
    r"(?:\s*[-–—]\s*\d{1,2}|\s+to\s+\d{1,2})?"
    r"\s*\+?\s*(?:years?|yrs?)\s+"
    r"(?:application development|software engineering|"
    r"data analysis|building|developing|working|programming)",
    re.IGNORECASE,
)

SENIOR_PATTERN = re.compile(
    r"\b(?:senior|sr|lead|manager|director|"
    r"principal|staff|executive|chief|head|vp)\b",
    re.IGNORECASE,
)

ENTRY_PATTERN = re.compile(
    r"\b(?:junior|jr|intern|internship|graduate|"
    r"trainee|fresher|entry[\s-]?level|"
    r"co[\s\-‑–]?op|working student)\b",
    re.IGNORECASE,
)

NO_EXPERIENCE_PATTERN = re.compile(
    r"\b(?:no (?:prior |previous |work )?"
    r"experience (?:is )?required|"
    r"fresh graduates (?:are )?welcome)\b",
    re.IGNORECASE,
)


def extract_experience_years(
    text: str,
) -> int | None:
    """Extract explicitly stated experience requirements."""

    text = str(text or "")

    matches = [
        int(match.group(1) or match.group(2))
        for match in EXPERIENCE_PATTERN.finditer(text)
    ]

    if matches:
        return max(matches)

    if NO_EXPERIENCE_PATTERN.search(text):
        return 0

    return None


def analyze_experience(
    title: str,
    experience_level: str = "",
    numeric_years=None,
    minimum_qualifications: str = "",
    job_description: str = "",
) -> dict:
    """Return inferred experience and fresher suitability."""

    title = str(title or "")
    level = str(experience_level or "").strip().lower()

    years = None

    try:
        value = float(numeric_years)

        if math.isfinite(value) and value >= 0:
            years = value

    except (TypeError, ValueError):
        pass

    source = "numeric_field" if years is not None else "unknown"

    qualification_years = extract_experience_years(
        minimum_qualifications
    )

    if qualification_years is not None:
        years = (
            max(years, qualification_years)
            if years is not None
            else qualification_years
        )
        source = "minimum_qualifications"

    if years is None:
        years = extract_experience_years(job_description)

        if years is not None:
            source = "job_description"

    if SENIOR_PATTERN.search(title) or level in {
        "senior", "lead", "director", "executive",
        "manager", "principal"
    }:
        return {
            "required_years": years,
            "category": "senior",
            "eligible": False,
            "source": "seniority_label",
        }

    if years is not None:
        if years <= 1:
            category = "entry"
        elif years <= 2:
            category = "stretch"
        else:
            category = "experienced"

        return {
            "required_years": years,
            "category": category,
            "eligible": category == "entry",
            "source": source,
        }

    if ENTRY_PATTERN.search(title) or level in {
        "entry", "intern", "junior",
        "fresher", "graduate", "trainee"
    }:
        return {
            "required_years": None,
            "category": "entry",
            "eligible": True,
            "source": "entry_level_label",
        }

    return {
        "required_years": None,
        "category": "unknown",
        "eligible": False,
        "source": "insufficient_evidence",
    }
