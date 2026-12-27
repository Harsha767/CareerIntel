
"""CareerIntel: Skill Gap Analysis Module.

Compares candidate skills against the skills required
for a selected job using consistent skill normalization
and stable job identifiers.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.recommendation.recommend_jobs import normalize_skill


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT
    / "data"
    / "processed"
    / "jobs"
    / "jobs_with_normalized_skills.csv"
)

OUTPUT_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 1. PARSE SKILLS
# =========================================================


def parse_skills(value: Any) -> set[str]:
    """Parse lists or delimited skill strings."""

    if value is None:
        return set()

    if isinstance(value, (list, tuple, set)):
        items = value

    else:

        try:
            if pd.isna(value):
                return set()
        except (TypeError, ValueError):
            pass

        text = str(value).strip()

        if not text:
            return set()

        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            parsed = None

        if isinstance(parsed, (list, tuple, set)):
            items = parsed

        elif isinstance(parsed, str):
            items = [parsed]

        else:
            items = re.split(r"[,;|]", text)

    return {
        skill
        for item in items
        if (skill := normalize_skill(item))
    }


# =========================================================
# 2. LOAD JOB DATA
# =========================================================


def load_jobs() -> pd.DataFrame:
    """Load the processed job dataset."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Job dataset not found: {DATA_FILE}"
        )

    jobs = pd.read_csv(
        DATA_FILE,
        low_memory=False,
    )

    # Generate stable IDs before filtering or sorting.
    # These IDs follow the same convention as the
    # adaptive hybrid recommender and knowledge graph.

    jobs["job_id"] = [
        f"job_{index + 1:06d}"
        for index in range(len(jobs))
    ]

    if not jobs["job_id"].is_unique:
        raise ValueError(
            "Duplicate job IDs detected."
        )

    if "title" not in jobs.columns:

        if "normalized_title" in jobs.columns:

            jobs["title"] = jobs["normalized_title"]

        else:

            raise ValueError(
                "The dataset needs a title or "
                "normalized_title column."
            )

    # Preserve compatibility with the current dataset.

    for column in [
        "company_name",
        "normalized_skills",
        "parsed_skills",
        "skills_required",
    ]:

        if column not in jobs.columns:
            jobs[column] = ""

    return jobs


# =========================================================
# 3. EXTRACT JOB REQUIREMENTS
# =========================================================


def get_required_skills(
    job: pd.Series,
) -> set[str]:
    """Collect skills from all available job skill columns."""

    required = set()

    for column in [
        "skills_required",
        "parsed_skills",
        "normalized_skills",
    ]:

        required.update(
            parse_skills(
                job.get(column, "")
            )
        )

    return required


# =========================================================
# 4. ANALYZE CANDIDATE SKILL GAPS
# =========================================================


def analyze_skill_gap(
    candidate_skills: list[str],
    job_title: str | None = None,
    company_name: str | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """
    Compare candidate skills against a selected job.

    Stable job IDs are preferred because multiple jobs
    can share the same title and company.

    Title and company matching remain supported for
    backward compatibility when the match is unique.
    """

    jobs = load_jobs()

    # Normalize candidate skills.

    candidate = {
        skill
        for item in candidate_skills
        if (skill := normalize_skill(item))
    }

    # Prefer stable job IDs.

    if job_id:

        matches = jobs[
            jobs["job_id"].eq(
                str(job_id).strip()
            )
        ].copy()

    # Fall back to title and company matching.

    elif job_title:

        title_mask = (
            jobs["title"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.casefold()
            .eq(
                job_title.strip().casefold()
            )
        )

        matches = jobs[title_mask].copy()

        if company_name:

            company_mask = (
                matches["company_name"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.casefold()
                .eq(
                    company_name.strip().casefold()
                )
            )

            matches = matches[company_mask]

    else:

        raise ValueError(
            "Provide a job ID or job title."
        )

    # Validate job selection.

    if matches.empty:

        raise ValueError(
            f"No matching job found: "
            f"job_id={job_id!r}, "
            f"title={job_title!r}, "
            f"company={company_name!r}"
        )

    if len(matches) > 1:

        raise ValueError(
            "Multiple matching jobs found. "
            "Provide a stable job_id."
        )

    job = matches.iloc[0]

    # Extract normalized job requirements.

    required = get_required_skills(job)

    if not required:

        raise ValueError(
            "No structured skills were found for this job. "
            "Skill-gap coverage cannot be calculated "
            "without identified requirements."
        )

    # Calculate possessed and missing skills.

    possessed = candidate.intersection(required)

    missing = required.difference(candidate)

    coverage = len(possessed) / len(required)

    gap_percentage = (1 - coverage) * 100

    company = job.get("company_name", "")

    if pd.isna(company):
        company = ""

    # Validate calculated results.

    assert possessed.isdisjoint(missing)

    assert possessed.union(missing) == required

    assert 0 <= coverage <= 1

    assert (
        len(possessed) + len(missing)
        == len(required)
    )

    return {
        "job_id": str(job["job_id"]),
        "job_title": str(job["title"]),
        "company_name": str(company),
        "candidate_skills": sorted(candidate),
        "required_skills": sorted(required),
        "possessed_skills": sorted(possessed),
        "missing_skills": sorted(missing),
        "matched_skill_count": len(possessed),
        "required_skill_count": len(required),
        "missing_skill_count": len(missing),
        "skill_coverage": round(coverage, 4),
        "skill_gap_percentage": round(
            gap_percentage,
            2,
        ),
    }


# =========================================================
# 5. SAVE SKILL-GAP RESULTS
# =========================================================


def save_skill_gap_report(
    report: dict[str, Any],
) -> Path:
    """Save a skill-gap report as JSON."""

    output_file = (
        OUTPUT_DIR
        / "skill_gap_report.json"
    )

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return output_file


# =========================================================
# 6. RUN THE MODULE
# =========================================================


if __name__ == "__main__":

    print("=" * 65)
    print("CAREERINTEL | SKILL GAP ANALYSIS")
    print("=" * 65)

    # Example candidate profile.

    candidate_skills = [
        "Python",
        "SQL",
        "Machine Learning",
        "Statistics",
        "Data Analysis",
        "Pandas",
        "Data Visualization",
    ]

    candidate_skill_set = {
        skill
        for item in candidate_skills
        if (skill := normalize_skill(item))
    }

    jobs = load_jobs()

    print(
        f"\nJobs loaded: {len(jobs):,}"
    )

    # Extract skills consistently from all skill columns.

    jobs["_required_skills"] = jobs.apply(
        get_required_skills,
        axis=1,
    )

    # Select jobs with usable skill information.

    eligible_jobs = jobs[
        jobs["_required_skills"].map(bool)
    ].copy()

    if eligible_jobs.empty:

        raise ValueError(
            "No jobs with structured skills were found."
        )

    # Count matching candidate skills.

    eligible_jobs["_match_count"] = (
        eligible_jobs["_required_skills"].apply(
            lambda required: len(
                candidate_skill_set.intersection(
                    required
                )
            )
        )
    )

    # Prefer jobs matching the candidate's skills.

    eligible_jobs = eligible_jobs[
        eligible_jobs["_match_count"] > 0
    ].sort_values(
        ["_match_count", "job_id"],
        ascending=[False, True],
    )

    if eligible_jobs.empty:

        raise ValueError(
            "No jobs matched the candidate's skills."
        )

    # Select the job with the highest skill overlap
    # for this standalone demonstration.

    target_job = eligible_jobs.iloc[0]

    # Analyze the exact job using its stable ID.

    report = analyze_skill_gap(
        candidate_skills=candidate_skills,
        job_id=str(
            target_job["job_id"]
        ),
    )

    # Display results.

    print("\nTarget job ID:")
    print(report["job_id"])

    print("\nTarget job:")
    print(report["job_title"])

    print("\nCompany:")
    print(report["company_name"])

    print("\nCandidate skills:")
    print(report["candidate_skills"])

    print("\nRequired skills:")
    print(report["required_skills"])

    print("\nSkills the candidate already possesses:")
    print(report["possessed_skills"])

    print("\nMissing skills:")
    print(report["missing_skills"])

    print("\nMatched skill count:")
    print(report["matched_skill_count"])

    print("\nRequired skill count:")
    print(report["required_skill_count"])

    print("\nMissing skill count:")
    print(report["missing_skill_count"])

    print("\nSkill coverage:")
    print(
        f'{report["skill_coverage"] * 100:.2f}%'
    )

    print("\nSkill gap:")
    print(
        f'{report["skill_gap_percentage"]:.2f}%'
    )

    # Validate the skill-gap report.

    print("\n" + "=" * 65)
    print("SKILL GAP VALIDATION")
    print("=" * 65)

    required = set(
        report["required_skills"]
    )

    possessed = set(
        report["possessed_skills"]
    )

    missing = set(
        report["missing_skills"]
    )

    candidate = set(
        report["candidate_skills"]
    )

    checks = {
        "Stable job ID available": bool(
            report["job_id"]
        ),
        "Required skills available": bool(
            required
        ),
        "Possessed skills belong to candidate": (
            possessed.issubset(candidate)
        ),
        "Missing skills absent from candidate": (
            missing.isdisjoint(candidate)
        ),
        "Possessed and missing skills disjoint": (
            possessed.isdisjoint(missing)
        ),
        "Complete requirement partition": (
            possessed.union(missing) == required
        ),
        "Valid coverage range": (
            0 <= report["skill_coverage"] <= 1
        ),
        "Valid gap percentage": (
            0 <= report["skill_gap_percentage"] <= 100
        ),
        "Correct skill counts": (
            report["matched_skill_count"]
            + report["missing_skill_count"]
            == report["required_skill_count"]
        ),
    }

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"{name}: {status}")

    passed_count = sum(checks.values())

    print(
        f"\nValidation tests passed: "
        f"{passed_count}/{len(checks)}"
    )

    assert all(checks.values()), (
        "Skill-gap validation failed."
    )

    # Save the report as JSON.

    output_file = save_skill_gap_report(
        report
    )

    print("\nReport saved to:")
    print(
        output_file.relative_to(ROOT)
    )

    print("\nSkill-gap analysis completed.")
