
"""
CAREERINTEL — Career-Focused Learning Recommender

Identifies skill-development priorities using either:

1. Personalized hybrid job recommendations.
2. Career-specific job records from the processed dataset.

Priority is based on the frequency of missing skills
among the selected job records.

This is descriptive analysis, not a claim that learning
a skill guarantees employment.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.recommendation.skill_gap_analyzer import (
    normalize_skill,
    get_required_skills,
)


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

RESULT_COLUMNS = [
    "priority",
    "skill",
    "jobs_requiring_skill",
    "job_frequency_percentage",
]


# =========================================================
# 1. LOAD PROCESSED JOB DATA
# =========================================================


def load_jobs() -> pd.DataFrame:
    """Load and validate the processed job dataset."""

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Processed dataset not found:\n{DATA_FILE}"
        )

    jobs = pd.read_csv(
        DATA_FILE,
        low_memory=False,
    )

    # Generate stable job IDs before filtering.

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
                "Missing title or normalized_title column."
            )

    # Ensure optional columns exist.

    for column in [
        "company_name",
        "normalized_skills",
        "skills_required",
        "parsed_skills",
    ]:

        if column not in jobs.columns:
            jobs[column] = ""

    jobs["title"] = (
        jobs["title"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    return jobs


# =========================================================
# 2. BUILD JOB SKILL SETS
# =========================================================


def build_job_skills(
    jobs: pd.DataFrame,
) -> list[set[str]]:
    """
    Extract normalized skills using the shared
    skill-gap analysis function.
    """

    return [
        get_required_skills(row)
        for _, row in jobs.iterrows()
    ]


# =========================================================
# 3. CAREER KEYWORDS
# =========================================================


CAREER_KEYWORDS = {
    "data science": [
        "data scientist",
        "data science",
        "data science and business intelligence",
    ],
    "data analyst": [
        "data analyst",
        "data analytics",
        "business data analyst",
        "business intelligence analyst",
    ],
    "data engineering": [
        "data engineer",
        "data engineering",
    ],
    "machine learning": [
        "machine learning",
        "ml engineer",
        "mlops",
        "ai scientist",
    ],
    "business intelligence": [
        "business intelligence",
        "bi analyst",
        "bi developer",
    ],
}


CAREER_ALIASES = {
    "data scientist": "data science",
    "data science": "data science",
    "data analytics": "data analyst",
    "data analysis": "data analyst",
    "data engineer": "data engineering",
    "machine learning engineer": "machine learning",
    "ml engineer": "machine learning",
    "bi analyst": "business intelligence",
    "business intelligence analyst": (
        "business intelligence"
    ),
}


# =========================================================
# 4. FILTER JOBS BY TARGET CAREER
# =========================================================


def filter_jobs_by_career(
    jobs: pd.DataFrame,
    career: str,
) -> pd.DataFrame:
    """Select jobs relevant to the chosen career."""

    career_key = career.casefold().strip()

    career_key = CAREER_ALIASES.get(
        career_key,
        career_key,
    )

    if career_key not in CAREER_KEYWORDS:

        supported = ", ".join(
            CAREER_KEYWORDS
        )

        raise ValueError(
            f"Unsupported career: {career!r}\n"
            f"Choose one of: {supported}"
        )

    keywords = CAREER_KEYWORDS[
        career_key
    ]

    pattern = "|".join(
        re.escape(keyword)
        for keyword in keywords
    )

    matching_mask = (
        jobs["title"]
        .fillna("")
        .astype(str)
        .str.contains(
            pattern,
            case=False,
            regex=True,
            na=False,
        )
    )

    career_jobs = jobs.loc[
        matching_mask
    ].copy()

    if career_jobs.empty:

        raise ValueError(
            f"No jobs found for career {career!r}."
        )

    return career_jobs


# =========================================================
# 5. PREPARE RECOMMENDED JOBS
# =========================================================


def prepare_recommended_jobs(
    recommended_jobs: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare personalized recommendation results.

    When stable job IDs are available, retrieve complete
    skill requirements from the original dataset.

    Otherwise, use the structured skill columns already
    present in the recommendation results.
    """

    if not isinstance(
        recommended_jobs,
        pd.DataFrame,
    ):

        raise TypeError(
            "recommended_jobs must be a pandas DataFrame."
        )

    jobs = recommended_jobs.copy()

    if jobs.empty:
        return jobs

    # Prefer stable job IDs.

    if "job_id" in jobs.columns:

        if jobs["job_id"].isna().any():

            raise ValueError(
                "Recommended jobs contain missing job IDs."
            )

        jobs["job_id"] = (
            jobs["job_id"]
            .astype(str)
            .str.strip()
        )

        if jobs["job_id"].eq("").any():

            raise ValueError(
                "Recommended jobs contain empty job IDs."
            )

        jobs = jobs.drop_duplicates(
            subset=["job_id"],
            keep="first",
        ).copy()

        source_jobs = load_jobs()

        source_jobs = source_jobs.set_index(
            "job_id",
            drop=False,
        )

        missing_ids = (
            set(jobs["job_id"])
            - set(source_jobs.index)
        )

        if missing_ids:

            raise ValueError(
                "Some recommended job IDs do not exist "
                f"in the current dataset: "
                f"{sorted(missing_ids)[:5]}"
            )

        # Retrieve complete skill requirements while
        # preserving the recommendation order.

        jobs = source_jobs.loc[
            jobs["job_id"].tolist()
        ].copy()

        jobs = jobs.reset_index(
            drop=True
        )

    else:

        # Compatibility with recommendation outputs
        # that do not yet expose stable job IDs.

        available_skill_columns = [
            column
            for column in [
                "normalized_skills",
                "parsed_skills",
                "skills_required",
            ]
            if column in jobs.columns
        ]

        if not available_skill_columns:

            raise ValueError(
                "Recommended jobs must contain job IDs "
                "or structured skill information."
            )

        # Remove duplicate recommendation records
        # when title and company are available.

        identity_columns = [
            column
            for column in [
                "title",
                "company_name",
            ]
            if column in jobs.columns
        ]

        if len(identity_columns) == 2:

            jobs = jobs.drop_duplicates(
                subset=(
                    identity_columns
                    + available_skill_columns
                ),
                keep="first",
            ).copy()

    return jobs


# =========================================================
# 6. CALCULATE LEARNING PRIORITIES
# =========================================================


def recommend_learning(
    candidate_skills,
    career="data science",
    top_n=15,
    recommended_jobs=None,
) -> pd.DataFrame:
    """
    Recommend missing skills based on their frequency
    among relevant job records.

    If recommended_jobs is supplied, use the personalized
    hybrid recommendation results.

    Otherwise, use career-based dataset filtering.
    """

    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):

        raise ValueError(
            "top_n must be a positive integer."
        )

    # Normalize the candidate's existing skills.

    candidate = {
        skill
        for item in candidate_skills
        if (skill := normalize_skill(item))
    }

    # Select the analysis source.

    if recommended_jobs is not None:

        career_jobs = prepare_recommended_jobs(
            recommended_jobs
        )

        analysis_source = (
            "personalized_recommendations"
        )

    else:

        jobs = load_jobs()

        career_jobs = filter_jobs_by_career(
            jobs,
            career,
        )

        analysis_source = (
            "career_dataset"
        )

    # Return a consistent empty result when necessary.

    if career_jobs.empty:

        result = pd.DataFrame(
            columns=RESULT_COLUMNS
        )

        result.attrs["jobs_analyzed"] = 0

        result.attrs["analysis_source"] = (
            analysis_source
        )

        return result

    # Extract complete normalized skill sets.

    career_jobs["skill_set"] = (
        build_job_skills(
            career_jobs
        )
    )

    # Exclude records without usable skills.

    career_jobs = career_jobs[
        career_jobs["skill_set"].map(bool)
    ].copy()

    total_jobs = len(career_jobs)

    if total_jobs == 0:

        result = pd.DataFrame(
            columns=RESULT_COLUMNS
        )

        result.attrs["jobs_analyzed"] = 0

        result.attrs["analysis_source"] = (
            analysis_source
        )

        return result

    # Count missing skill frequencies.

    skill_frequency = {}

    for skill_set in career_jobs["skill_set"]:

        # Count each missing skill at most once per job.

        missing_skills = (
            skill_set.difference(candidate)
        )

        for skill in missing_skills:

            skill_frequency[skill] = (
                skill_frequency.get(skill, 0)
                + 1
            )

    recommendations = []

    for skill, frequency in skill_frequency.items():

        recommendations.append({
            "skill": skill,
            "jobs_requiring_skill": frequency,
            "job_frequency_percentage": round(
                frequency / total_jobs * 100,
                2,
            ),
        })

    if not recommendations:

        result = pd.DataFrame(
            columns=RESULT_COLUMNS
        )

        result.attrs["jobs_analyzed"] = (
            total_jobs
        )

        result.attrs["analysis_source"] = (
            analysis_source
        )

        return result

    # Rank missing skills by job frequency.

    result = pd.DataFrame(
        recommendations
    )

    result = result.sort_values(
        [
            "jobs_requiring_skill",
            "skill",
        ],
        ascending=[
            False,
            True,
        ],
    ).head(
        top_n
    ).reset_index(
        drop=True
    )

    # Assign learning priority.

    result.insert(
        0,
        "priority",
        range(
            1,
            len(result) + 1,
        ),
    )

    # Attach analysis metadata.

    result.attrs["jobs_analyzed"] = (
        total_jobs
    )

    result.attrs["analysis_source"] = (
        analysis_source
    )

    # Validate recommendation calculations.

    assert result["skill"].is_unique

    assert set(
        result["skill"]
    ).isdisjoint(candidate)

    assert result[
        "jobs_requiring_skill"
    ].between(
        1,
        total_jobs,
    ).all()

    assert result[
        "job_frequency_percentage"
    ].between(
        0,
        100,
    ).all()

    assert len(result) <= top_n

    return result


# =========================================================
# 7. VALIDATE LEARNING RECOMMENDATIONS
# =========================================================


def validate_recommendations(
    recommendations: pd.DataFrame,
    candidate_skills,
    top_n=15,
) -> dict[str, bool]:
    """Validate the generated learning priorities."""

    candidate = {
        skill
        for item in candidate_skills
        if (skill := normalize_skill(item))
    }

    total_jobs = recommendations.attrs.get(
        "jobs_analyzed",
        0,
    )

    checks = {
        "Required output columns available": (
            set(RESULT_COLUMNS).issubset(
                recommendations.columns
            )
        ),
        "Unique recommended skills": (
            recommendations["skill"].is_unique
        ),
        "Existing candidate skills excluded": (
            set(
                recommendations["skill"]
            ).isdisjoint(candidate)
        ),
        "Valid frequency percentages": (
            recommendations[
                "job_frequency_percentage"
            ].between(
                0,
                100,
            ).all()
        ),
        "Valid job frequency counts": (
            recommendations[
                "jobs_requiring_skill"
            ].between(
                1,
                total_jobs,
            ).all()
        ),
        "Correct priority sequence": (
            recommendations[
                "priority"
            ].tolist()
            == list(
                range(
                    1,
                    len(recommendations) + 1,
                )
            )
        ),
        "Descending frequency ranking": (
            recommendations[
                "jobs_requiring_skill"
            ].is_monotonic_decreasing
        ),
        "Valid recommendation limit": (
            len(recommendations) <= top_n
        ),
    }

    # Verify frequency percentages independently.

    if recommendations.empty:

        checks[
            "Correct frequency calculations"
        ] = True

    elif total_jobs > 0:

        expected = (
            recommendations[
                "jobs_requiring_skill"
            ]
            / total_jobs
            * 100
        ).round(2)

        actual = recommendations[
            "job_frequency_percentage"
        ]

        checks[
            "Correct frequency calculations"
        ] = bool(
            (
                (expected - actual).abs()
                < 0.000001
            ).all()
        )

    else:

        checks[
            "Correct frequency calculations"
        ] = False

    return checks


# =========================================================
# 8. SAVE RESULTS
# =========================================================


def save_recommendations(
    recommendations: pd.DataFrame,
) -> Path:
    """Save learning priorities to a CSV report."""

    output_file = (
        OUTPUT_DIR
        / "learning_recommendations.csv"
    )

    recommendations.to_csv(
        output_file,
        index=False,
    )

    return output_file


# =========================================================
# 9. MAIN EXECUTION
# =========================================================


if __name__ == "__main__":

    print("=" * 70)
    print(
        "CAREERINTEL | CAREER-FOCUSED LEARNING RECOMMENDER"
    )
    print("=" * 70)

    candidate_skills = [
        "Python",
        "SQL",
        "Machine Learning",
        "Statistics",
        "Data Analysis",
        "Pandas",
        "Data Visualization",
    ]

    target_career = "data science"

    top_n = 15

    print(
        f"\nTarget career: {target_career.title()}"
    )

    print("\nCandidate skills:")

    print(
        ", ".join(
            sorted(candidate_skills)
        )
    )

    # Run the standalone career-based analysis.

    recommendations = recommend_learning(
        candidate_skills=candidate_skills,
        career=target_career,
        top_n=top_n,
    )

    print(
        "\nAnalysis source:",
        recommendations.attrs.get(
            "analysis_source",
            "unknown",
        ),
    )

    print(
        "Jobs analyzed:",
        recommendations.attrs.get(
            "jobs_analyzed",
            0,
        ),
    )

    print(
        "Learning recommendations:",
        len(recommendations),
    )

    if recommendations.empty:

        print(
            "\nNo additional missing skills were identified "
            "among the analyzed job records."
        )

    else:

        print(
            "\nTOP SKILLS TO CONSIDER LEARNING\n"
        )

        print(
            recommendations.to_string(
                index=False
            )
        )

    # Validate learning priorities.

    print("\n" + "=" * 70)
    print("LEARNING RECOMMENDATION VALIDATION")
    print("=" * 70)

    checks = validate_recommendations(
        recommendations=recommendations,
        candidate_skills=candidate_skills,
        top_n=top_n,
    )

    for name, passed in checks.items():

        status = (
            "PASS"
            if passed
            else "FAIL"
        )

        print(
            f"{name}: {status}"
        )

    passed_count = sum(
        checks.values()
    )

    print(
        f"\nValidation tests passed: "
        f"{passed_count}/{len(checks)}"
    )

    assert all(checks.values()), (
        "Learning recommendation validation failed."
    )

    # Save the results, including a valid empty report
    # if no additional missing skills were identified.

    output_file = save_recommendations(
        recommendations
    )

    print("\nReport saved to:")

    print(
        output_file.relative_to(ROOT)
    )

    print(
        "\nLearning analysis completed successfully."
    )
