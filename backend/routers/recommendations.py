
"""
CareerIntel — Recommendation API Router.

Provides adaptive hybrid job recommendations,
job-specific skill gap analysis, and personalized
learning recommendations.
"""

from pathlib import Path
from typing import Optional

import logging
import sys

import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =========================================================
# RECOMMENDATION MODULE IMPORTS
# =========================================================

from src.recommendation.semantic_recommender import (
    recommend_jobs,
)

from src.recommendation.skill_gap_analyzer import (
    analyze_skill_gap,
)

from src.recommendation.learning_recommender import (
    recommend_learning,
)


logger = logging.getLogger(__name__)


# =========================================================
# ROUTER CONFIGURATION
# =========================================================

router = APIRouter(
    prefix="/api",
    tags=["Recommendations"],
)


# =========================================================
# 1. REQUEST MODELS
# =========================================================


class RecommendationRequest(BaseModel):

    profile: str = Field(min_length=1)

    preferred_skills: Optional[list[str]] = None

    target_role: Optional[str] = None

    experience_level: Optional[str] = None

    top_k: int = Field(
        default=10,
        ge=1,
        le=50,
    )

    min_similarity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )


class SkillGapRequest(BaseModel):

    candidate_skills: list[str] = Field(
        default_factory=list,
    )

    job_id: str = Field(
        min_length=1,
        pattern=r"^job_\d{6}$",
    )


class LearningRecommendationRequest(BaseModel):

    candidate_skills: list[str] = Field(
        default_factory=list,
    )

    job_ids: list[str] = Field(
        min_length=1,
        max_length=50,
    )

    top_n: int = Field(
        default=15,
        ge=1,
        le=50,
    )


# =========================================================
# 2. RESPONSE SERIALIZATION
# =========================================================


def dataframe_to_records(
    dataframe: pd.DataFrame,
) -> list[dict]:
    """Convert a DataFrame into JSON-compatible records."""

    if dataframe.empty:
        return []

    clean_dataframe = dataframe.astype(object).where(
        dataframe.notna(),
        None,
    )

    return clean_dataframe.to_dict(
        orient="records",
    )


# =========================================================
# 3. ADAPTIVE HYBRID JOB RECOMMENDATIONS
# =========================================================


@router.post("/recommendations")
def get_recommendations(
    request: RecommendationRequest,
):
    """
    Generate personalized job recommendations using:

    - Semantic similarity
    - TF-IDF similarity
    - Direct skill matching
    - Knowledge graph skill matching
    - Adaptive fallback ranking
    """

    try:

        results = recommend_jobs(
            profile=request.profile,
            preferred_skills=request.preferred_skills,
            top_k=request.top_k,
            min_similarity=request.min_similarity,
            target_role=request.target_role,
            experience_level=request.experience_level,
        )

        results = results.copy()

        # Preserve compatibility with frontend components
        # that previously displayed content_score.
        # This field now represents the TF-IDF component.

        if (
            "tfidf_score" in results.columns
            and "content_score" not in results.columns
        ):

            results["content_score"] = (
                results["tfidf_score"]
            )

        records = dataframe_to_records(
            results
        )

        graph_enabled_count = 0

        if "graph_available" in results.columns:

            graph_enabled_count = int(
                results["graph_available"]
                .fillna(False)
                .sum()
            )

        fallback_count = (
            len(records) - graph_enabled_count
        )

        return {
            "status": "success",
            "engine": "adaptive_hybrid",
            "total": len(records),
            "recommendations": records,
            "ranking_summary": {
                "graph_enabled_jobs": (
                    graph_enabled_count
                ),
                "adaptive_fallback_jobs": (
                    fallback_count
                ),
            },
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        logger.exception(
            "Hybrid recommendation generation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Recommendation generation failed.",
        ) from exc


# =========================================================
# 4. JOB-SPECIFIC SKILL GAP ANALYSIS
# =========================================================


@router.post("/skill-gap")
def get_skill_gap(
    request: SkillGapRequest,
):
    """
    Analyze the candidate's skill gaps for a selected job.

    Stable job IDs ensure that the exact recommended
    job is analyzed.
    """

    try:

        report = analyze_skill_gap(
            candidate_skills=request.candidate_skills,
            job_id=request.job_id,
        )

        return {
            "status": "success",
            "analysis": report,
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        logger.exception(
            "Skill gap analysis failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Skill gap analysis failed.",
        ) from exc


# =========================================================
# 5. PERSONALIZED LEARNING RECOMMENDATIONS
# =========================================================


@router.post("/learning-recommendations")
def get_learning_recommendations(
    request: LearningRecommendationRequest,
):
    """
    Identify missing skills across the candidate's
    selected job recommendations.

    Job IDs are used to retrieve complete skill
    requirements from the processed dataset.
    """

    try:

        job_ids = list(
            dict.fromkeys(
                job_id.strip()
                for job_id in request.job_ids
            )
        )

        if not job_ids or any(
            not job_id
            for job_id in job_ids
        ):

            raise ValueError(
                "Valid job IDs are required."
            )

        recommended_jobs = pd.DataFrame({
            "job_id": job_ids,
        })

        results = recommend_learning(
            candidate_skills=request.candidate_skills,
            recommended_jobs=recommended_jobs,
            top_n=request.top_n,
        )

        jobs_analyzed = int(
            results.attrs.get(
                "jobs_analyzed",
                0,
            )
        )

        analysis_source = results.attrs.get(
            "analysis_source",
            "personalized_recommendations",
        )

        records = dataframe_to_records(
            results
        )

        return {
            "status": "success",
            "analysis_source": analysis_source,
            "jobs_analyzed": jobs_analyzed,
            "total": len(records),
            "learning_recommendations": records,
        }

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        logger.exception(
            "Learning recommendation generation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Learning recommendation generation failed.",
        ) from exc
