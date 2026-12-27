
"""
CareerIntel: Adaptive Hybrid Job Recommendation Engine.

Features:
1. Transformer-based semantic similarity.
2. TF-IDF content similarity.
3. Technical skill matching.
4. Knowledge graph skill matching.
5. Experience-aware filtering.
6. Target-role filtering.
7. Cached job embeddings.
8. Adaptive hybrid scoring.
9. Duplicate recommendation removal.
10. Recommendation validation and CSV export.
"""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.recommendation.recommend_jobs import (
    filter_by_experience,
    filter_by_target_role,
)
from src.recommendation.recommend_jobs import (
    normalize_skill as normalize_technical_skill,
)
from src.recommendation.recommend_jobs import (
    parse_skills as parse_technical_skills,
)

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT
    / "data"
    / "processed"
    / "jobs"
    / "jobs_with_normalized_skills.csv"
)

SEMANTIC_MATCHES_FILE = (
    ROOT
    / "data"
    / "processed"
    / "jobs"
    / "jobs_graph_ready_onet_mapping.csv"
)

OUTPUT_DIR = ROOT / "results"

CACHE_DIR = (
    ROOT
    / "data"
    / "processed"
    / "embeddings"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Hybrid recommendation weights.

SEMANTIC_WEIGHT = 0.45
SKILL_WEIGHT = 0.25
TFIDF_WEIGHT = 0.15
GRAPH_WEIGHT = 0.15

# Knowledge graph files.

GRAPH_DIR = (
    ROOT
    / "data"
    / "processed"
    / "knowledge_graph"
)

JOB_OCCUPATION_FILE = (
    GRAPH_DIR / "job_occupation_edges.csv"
)

OCCUPATION_SKILL_FILE = (
    GRAPH_DIR / "occupation_skill_edges.csv"
)

GRAPH_SKILL_WEIGHTS = {
    "ESSENTIAL_SKILL": 1.0,
    "TRANSFERABLE_SKILL": 0.7,
    "SOFTWARE_SKILL": 0.8,
}

# Initialize the transformer model.

MODEL = SentenceTransformer(MODEL_NAME)


# ============================================================
# 2. TEXT CLEANING
# ============================================================

def clean(value):
    """Convert missing or structured values into clean text."""

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""

    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if text.startswith("[") and text.endswith("]"):

        try:
            parsed = ast.literal_eval(text)

            if isinstance(parsed, (list, tuple, set)):
                text = " ".join(
                    str(item) for item in parsed
                )

        except (ValueError, SyntaxError):
            pass

    return re.sub(r"\s+", " ", text).strip()


# ============================================================
# 3. KNOWLEDGE GRAPH SKILL NORMALIZATION
# ============================================================

SKILL_ALIASES = {
    "py": "python",
    "structured query language": "sql",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "ml": "machine learning",
    "data visualisation": "data visualization",
    "ms excel": "excel",
    "python": "programming",
    "sql": "data base user interface and query software",
    "excel": "spreadsheet software",
    "pandas": "data mining software",
    "data analysis": "business intelligence and data analysis software",
    "data visualization": "business intelligence and data analysis software",
    "statistics": "mathematics",
    "machine learning": "analytical or scientific software",
    "deep learning": "analytical or scientific software",
    "model evaluation": "systems evaluation",
    "model deployment": "application server software",
}


def normalize_skill(skill):
    """Normalize skills for knowledge graph matching."""

    text = clean(skill).casefold()

    text = re.sub(r"\s+", " ", text).strip()

    return SKILL_ALIASES.get(text, text)


def normalize_skill_set(skills):
    """Normalize an iterable of graph skills."""

    return {
        normalized
        for skill in skills
        if (normalized := normalize_skill(skill))
    }


# ============================================================
# 4. ROBUST GRAPH SKILL PARSING
# ============================================================

def parse_skills(value, candidate_skills=None):
    """
    Parse skills from structured lists, delimited strings,
    or space-separated skill phrases.
    """

    if value is None:
        return set()

    if isinstance(value, (list, tuple, set)):
        return normalize_skill_set(value)

    text = str(value).strip()

    if not text or text.casefold() in {"nan", "none"}:
        return set()

    try:
        parsed = ast.literal_eval(text)

    except (ValueError, SyntaxError):
        parsed = None

    if isinstance(parsed, (list, tuple, set)):
        return normalize_skill_set(parsed)

    if isinstance(parsed, str):
        text = parsed

    if re.search(r"[,;|]", text):

        items = re.split(r"[,;|]", text)

        return normalize_skill_set(items)

    normalized_text = normalize_skill(text)

    if candidate_skills:

        matched = set()

        normalized_candidates = normalize_skill_set(
            candidate_skills
        )

        for skill in normalized_candidates:

            pattern = (
                r"(?<!\w)"
                + re.escape(skill)
                + r"(?!\w)"
            )

            if re.search(pattern, normalized_text):
                matched.add(skill)

        return matched

    return (
        {normalized_text}
        if normalized_text
        else set()
    )


# ============================================================
# 5. LOAD AND PREPARE JOB DATA
# ============================================================

def load_jobs():
    """Load, clean, and prepare job records."""

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"\nJob dataset not found:\n{DATA_FILE}\n\n"
            "Make sure jobs_with_normalized_skills.csv "
            "exists inside data/processed/jobs/."
        )

    print(f"Loading jobs from: {DATA_FILE}")

    jobs = pd.read_csv(
        DATA_FILE,
        low_memory=False,
    )


    jobs["job_id"] = [
        f"job_{index + 1:06d}"
        for index in range(len(jobs))
    ]

    assert jobs["job_id"].is_unique, (
        "Duplicate source job IDs"
    )


    required_columns = {
        "title",
        "job_text",
    }

    missing_columns = (
        required_columns - set(jobs.columns)
    )

    if missing_columns:

        raise ValueError(
            "Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    jobs = jobs.copy()

    # Clean relevant text columns.

    text_columns = [
        "title",
        "job_text",
        "normalized_skills",
        "parsed_skills",
        "skills_required",
        "industry",
        "function",
        "experience_level",
        "employment_type",
        "work_model",
        "education_level",
    ]

    for column in text_columns:

        if column not in jobs.columns:
            jobs[column] = ""

        if column in {
            "normalized_skills",
            "parsed_skills",
            "skills_required",
        }:

            jobs[column] = (
                jobs[column]
                .fillna("")
                .astype(str)
            )

        else:

            jobs[column] = jobs[column].map(clean)

    if "company_name" not in jobs.columns:
        jobs["company_name"] = ""

    if "normalized_title" not in jobs.columns:
        jobs["normalized_title"] = jobs["title"]

    # Select the best available skill source.

    jobs["normalized_skills"] = jobs.apply(
        lambda row: (
            row["normalized_skills"]
            or row["parsed_skills"]
            or row["skills_required"]
        ),
        axis=1,
    )

    # Build searchable job text.
    # Preserve the existing embedding text format.

    searchable_columns = [
        "title",
        "job_text",
        "normalized_skills",
        "industry",
        "function",
        "experience_level",
        "employment_type",
        "work_model",
        "education_level",
    ]

    jobs["search_text"] = (
        jobs[searchable_columns]
        .fillna("")
        .agg(" ".join, axis=1)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    jobs = jobs[
        jobs["search_text"].ne("")
    ].reset_index(drop=True)

    if jobs.empty:

        raise ValueError(
            "No searchable jobs remain after preprocessing."
        )

    print(
        f"Searchable jobs loaded: {len(jobs):,}"
    )

    return jobs


# ============================================================
# 6. JOB EMBEDDINGS AND CACHE
# ============================================================

def get_job_embeddings(jobs):
    """
    Load cached transformer embeddings when possible.

    Recompute embeddings if the job text has changed.
    """

    embedding_file = (
        CACHE_DIR / "job_embeddings.npy"
    )

    text_file = (
        CACHE_DIR / "job_embedding_texts.csv"
    )

    current_texts = jobs["search_text"].tolist()

    # Validate the existing embedding cache.

    if embedding_file.exists() and text_file.exists():

        try:

            cached_texts = (
                pd.read_csv(text_file)["search_text"]
                .fillna("")
                .tolist()
            )

            if cached_texts == current_texts:

                embeddings = np.load(
                    embedding_file,
                    allow_pickle=False,
                )

                expected_dimension = (
                    MODEL.get_sentence_embedding_dimension()
                )

                if (
                    embeddings.ndim == 2
                    and embeddings.shape[0] == len(jobs)
                    and embeddings.shape[1] == expected_dimension
                    and np.isfinite(embeddings).all()
                ):

                    print("Using cached job embeddings.")

                    return embeddings

        except (
            OSError,
            ValueError,
            KeyError,
        ):

            print(
                "Existing embedding cache is invalid."
            )

    # Generate fresh embeddings when required.

    print(
        f"Generating embeddings for {len(jobs):,} jobs..."
    )

    print("The first run may take several minutes.")

    embeddings = MODEL.encode(
        current_texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    np.save(
        embedding_file,
        embeddings,
    )

    pd.DataFrame(
        {"search_text": current_texts}
    ).to_csv(
        text_file,
        index=False,
    )

    print(
        f"Embeddings cached at: {embedding_file}"
    )

    return embeddings


# ============================================================
# 7. DIRECT TECHNICAL SKILL MATCHING
# ============================================================

def calculate_skill_matches(
    jobs,
    user_skills,
):
    """
    Calculate direct technical skill coverage.

    Coverage =
        Number of matching candidate skills
        divided by total candidate skills.
    """

    coverage_scores = []

    matching_skills_list = []

    normalized_user_skills = {
        skill
        for item in user_skills
        if (skill := normalize_technical_skill(item))
    }

    for _, row in jobs.iterrows():

        job_skills = set()

        for column in [
            "normalized_skills",
            "parsed_skills",
            "skills_required",
        ]:

            job_skills.update(
                parse_technical_skills(
                    row.get(column, "")
                )
            )

        matching_skills = (
            normalized_user_skills & job_skills
        )

        coverage = (
            len(matching_skills)
            / len(normalized_user_skills)
            if normalized_user_skills
            else 0.0
        )

        coverage_scores.append(coverage)

        matching_skills_list.append(
            ", ".join(sorted(matching_skills))
        )

    return (
        np.asarray(
            coverage_scores,
            dtype=float,
        ),
        matching_skills_list,
    )


# ============================================================
# 8. KNOWLEDGE GRAPH SKILL MATCHING
# ============================================================

def load_knowledge_graph():
    """
    Load job-to-occupation and occupation-to-skill
    relationships.
    """

    if not JOB_OCCUPATION_FILE.exists():

        print(
            "Knowledge graph unavailable. "
            "Using adaptive ranking."
        )

        return {}, {}

    if not OCCUPATION_SKILL_FILE.exists():

        print(
            "Occupation skill edges unavailable. "
            "Using adaptive ranking."
        )

        return {}, {}

    job_edges = pd.read_csv(
        JOB_OCCUPATION_FILE
    )

    skill_edges = pd.read_csv(
        OCCUPATION_SKILL_FILE
    )

    # Build job-to-occupation mapping.

    job_occupation = {}

    for _, row in job_edges.iterrows():

        job_id = str(
            row["job_id"]
        ).strip()

        occupation_id = str(
            row["occupation_id"]
        ).strip()

        job_occupation[job_id] = occupation_id

    # Build occupation-to-weighted-skills mapping.

    occupation_skills = {}

    for _, row in skill_edges.iterrows():

        occupation_id = str(
            row["occupation_id"]
        ).strip()

        skill_name = normalize_skill(
            row["skill_name"]
        )

        relationship = str(
            row["relationship"]
        ).strip().upper()

        if not skill_name:
            continue

        weight = GRAPH_SKILL_WEIGHTS.get(
            relationship,
            0.0,
        )

        if weight <= 0:
            continue

        importance = pd.to_numeric(
            row.get("importance"),
            errors="coerce",
        )

        if pd.isna(importance):
            importance = 1.0

        importance_factor = max(
            0.0,
            min(
                float(importance) / 5.0,
                1.0,
            ),
        )

        final_weight = (
            weight * importance_factor
        )

        occupation_skills.setdefault(
            occupation_id,
            {},
        )[skill_name] = final_weight

    return (
        job_occupation,
        occupation_skills,
    )


def calculate_graph_skill_matches(
    jobs,
    user_skills,
    evaluation_job_occupations=None,
    return_availability=False,
):
    """
    Calculate knowledge graph skill coverage.

    Production mode uses existing semantic job mappings.

    Evaluation mode uses an evaluation-specific mapping
    of composite job keys to O*NET occupation IDs.

    return_availability=True returns three values:
        graph scores,
        graph matching skills,
        graph availability.

    The default preserves the original two-value return
    format for existing evaluation scripts.
    """

    graph_scores = np.zeros(
        len(jobs),
        dtype=float,
    )

    graph_matching_skills = [""] * len(jobs)

    graph_available = np.zeros(
        len(jobs),
        dtype=bool,
    )

    def build_result():

        if return_availability:

            return (
                graph_scores,
                graph_matching_skills,
                graph_available,
            )

        return (
            graph_scores,
            graph_matching_skills,
        )

    if not user_skills or jobs.empty:

        return build_result()

    job_occupation, occupation_skills = (
        load_knowledge_graph()
    )

    if not occupation_skills:

        return build_result()


    production_jobs = (
        jobs.fillna("")
        .copy()
        .reset_index(drop=True)
    )

    # Preserve the existing evaluation workflow.

    if evaluation_job_occupations is not None:

        def make_key(row):

            title = clean(
                row.get("normalized_title", "")
            )

            if not title:

                title = clean(
                    row.get("title", "")
                )

            company = clean(
                row.get("company_name", "")
            )

            return (
                title.casefold()
                + "|"
                + company.casefold()
            )

        production_jobs["_key"] = (
            production_jobs.apply(
                make_key,
                axis=1
            )
        )

        graph_key_to_id = {
            key: key
            for key in production_jobs["_key"]
        }

        job_occupation = (
            evaluation_job_occupations
        )

    else:

        # Production graph matching uses original
        # dataset job IDs instead of title/company keys.

        if "job_id" not in production_jobs.columns:

            raise ValueError(
                "Stable job IDs are missing from jobs."
            )

        production_jobs["_key"] = (
            production_jobs["job_id"]
            .astype(str)
            .str.strip()
        )

        assert production_jobs["_key"].is_unique, (
            "Duplicate production job IDs"
        )

        graph_key_to_id = {
            job_id: job_id
            for job_id in production_jobs["_key"]
            if job_id in job_occupation
        }


    # Calculate graph coverage for each job.

    normalized_user_skills = normalize_skill_set(user_skills)

    for index, row in production_jobs.iterrows():

        key = row["_key"]

        graph_job_id = graph_key_to_id.get(
            key
        )

        if graph_job_id is None:
            continue

        occupation_id = job_occupation.get(
            graph_job_id
        )

        if occupation_id is None:
            continue

        available_skills = occupation_skills.get(
            occupation_id,
            {},
        )

        if not available_skills:
            continue

        total_weight = sum(
            available_skills.values()
        )

        if total_weight <= 0:
            continue

        # Valid graph data exists, even if skill overlap
        # is zero.

        graph_available[index] = True

        matched = (
            normalized_user_skills.intersection(
                available_skills.keys()
            )
        )

        matched_weight = sum(
            available_skills[skill]
            for skill in matched
        )

        graph_scores[index] = (
            matched_weight / total_weight
        )

        graph_matching_skills[index] = (
            ", ".join(sorted(matched))
        )

    return build_result()


# ============================================================
# 9. ADAPTIVE HYBRID JOB RECOMMENDATION
# ============================================================

def recommend_jobs(
    profile,
    preferred_skills=None,
    top_k=10,
    min_similarity=0.0,
    target_role=None,
    experience_level=None,
):
    """
    Recommend jobs using adaptive hybrid ranking.

    Standard weights:
        Semantic similarity: 45%
        Technical skill matching: 25%
        TF-IDF similarity: 15%
        Knowledge graph matching: 15%

    When graph data is unavailable, its weight is
    redistributed proportionally among the remaining
    scoring components.
    """

    # --------------------------------------------------------
    # Validate inputs.
    # --------------------------------------------------------

    if (
        not isinstance(profile, str)
        or not profile.strip()
    ):

        raise ValueError(
            "Provide a non-empty career profile."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):

        raise ValueError(
            "top_k must be a positive integer."
        )

    if not 0.0 <= min_similarity <= 1.0:

        raise ValueError(
            "min_similarity must be between 0 and 1."
        )

    output_columns = [
        "job_id",
        "title",
        "company_name",
        "industry",
        "function",
        "experience_level",
        "work_model",
        "employment_type",
        "normalized_skills",
        "parsed_skills",
        "skills_required",
        "matching_skills",
        "graph_matching_skills",
        "semantic_score",
        "tfidf_score",
        "skill_coverage",
        "graph_skill_coverage",
        "graph_available",
        "recommendation_score",
    ]

    # --------------------------------------------------------
    # Load job data.
    # --------------------------------------------------------

    jobs = load_jobs()

    user_skills = {
        skill
        for item in (preferred_skills or [])
        if (skill := normalize_technical_skill(item))
    }

    print("\nProfile skills:")

    print(sorted(user_skills))

    # --------------------------------------------------------
    # Load cached embeddings.
    # --------------------------------------------------------

    job_embeddings = get_job_embeddings(jobs)

    jobs = jobs.copy()

    # Preserve original embedding positions before
    # filtering resets DataFrame indices.

    jobs["_embedding_index"] = np.arange(
        len(jobs),
        dtype=int,
    )

    total_jobs = len(jobs)

    # --------------------------------------------------------
    # Experience filtering.
    # --------------------------------------------------------

    if experience_level:

        jobs = filter_by_experience(
            jobs,
            experience_level,
        )

    print(
        f"Jobs after experience filtering: "
        f"{len(jobs)} / {total_jobs}"
    )

    experience_filtered_count = len(jobs)

    # --------------------------------------------------------
    # Target-role filtering.
    # --------------------------------------------------------

    if target_role and not jobs.empty:

        jobs = filter_by_target_role(
            jobs,
            target_role,
        )

    print(
        f"Jobs after target-role filtering: "
        f"{len(jobs)} / {experience_filtered_count}"
    )

    if jobs.empty:

        print("No eligible jobs found.")

        return pd.DataFrame(
            columns=output_columns
        )

    # --------------------------------------------------------
    # Retrieve correctly aligned embeddings.
    # --------------------------------------------------------

    selected_indices = jobs[
        "_embedding_index"
    ].to_numpy(dtype=int)

    job_embeddings = job_embeddings[
        selected_indices
    ]

    jobs = jobs.reset_index(drop=True)

    # --------------------------------------------------------
    # Encode candidate profile.
    # --------------------------------------------------------

    profile_embedding = MODEL.encode(
        [profile.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # --------------------------------------------------------
    # Semantic similarity.
    # --------------------------------------------------------

    semantic_scores = cosine_similarity(
        profile_embedding,
        job_embeddings,
    ).ravel()

    semantic_scores = np.clip(
        semantic_scores,
        0.0,
        1.0,
    )

    # --------------------------------------------------------
    # TF-IDF similarity.
    # --------------------------------------------------------

    enhanced_profile = " ".join(
        part
        for part in [
            profile.strip(),
            target_role or "",
            " ".join(sorted(user_skills)),
        ]
        if part
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=100000,
        sublinear_tf=True,
    )

    job_tfidf = vectorizer.fit_transform(
        jobs["search_text"]
    )

    profile_tfidf = vectorizer.transform(
        [enhanced_profile]
    )

    tfidf_scores = cosine_similarity(
        profile_tfidf,
        job_tfidf,
    ).ravel()

    # --------------------------------------------------------
    # Direct technical skill matching.
    # --------------------------------------------------------

    (
        skill_scores,
        matching_skills_list,
    ) = calculate_skill_matches(
        jobs,
        user_skills,
    )

    # --------------------------------------------------------
    # Knowledge graph skill matching.
    # --------------------------------------------------------

    (
        graph_skill_scores,
        graph_matching_skills,
        graph_available,
    ) = calculate_graph_skill_matches(
        jobs,
        user_skills,
        return_availability=True,
    )

    print(
        "Eligible jobs with graph data: "
        f"{int(graph_available.sum())}/{len(jobs)}"
    )

    # --------------------------------------------------------
    # Adaptive hybrid scoring.
    # --------------------------------------------------------

    if user_skills:

        base_scores = (
            SEMANTIC_WEIGHT * semantic_scores
            + SKILL_WEIGHT * skill_scores
            + TFIDF_WEIGHT * tfidf_scores
        )

        base_weight = (
            SEMANTIC_WEIGHT
            + SKILL_WEIGHT
            + TFIDF_WEIGHT
        )

        recommendation_scores = np.where(
            graph_available,

            (
                base_scores
                + GRAPH_WEIGHT * graph_skill_scores
            ) / (
                base_weight + GRAPH_WEIGHT
            ),

            base_scores / base_weight,
        )

    else:

        # Without candidate skills, use semantic and
        # TF-IDF similarity with normalized weights.

        recommendation_scores = (
            SEMANTIC_WEIGHT * semantic_scores
            + TFIDF_WEIGHT * tfidf_scores
        ) / (
            SEMANTIC_WEIGHT + TFIDF_WEIGHT
        )

    # --------------------------------------------------------
    # Construct recommendation results.
    # --------------------------------------------------------

    results = jobs.copy()

    results["semantic_score"] = (
        semantic_scores
    )

    results["tfidf_score"] = (
        tfidf_scores
    )

    results["skill_coverage"] = (
        skill_scores
    )

    results["graph_skill_coverage"] = (
        graph_skill_scores
    )

    results["graph_available"] = (
        graph_available
    )

    results["graph_matching_skills"] = (
        graph_matching_skills
    )

    results["matching_skills"] = (
        matching_skills_list
    )

    results["recommendation_score"] = (
        recommendation_scores
    )

    # --------------------------------------------------------
    # Filter by semantic similarity.
    # --------------------------------------------------------

    results = results[
        results["semantic_score"] >= min_similarity
    ].copy()

    # Require at least one direct technical skill match
    # when candidate skills are supplied.

    if user_skills:

        results = results[
            results["skill_coverage"] > 0
        ].copy()

    # --------------------------------------------------------
    # Rank recommendations.
    # --------------------------------------------------------

    results = results.sort_values(
        [
            "recommendation_score",
            "semantic_score",
        ],
        ascending=False,
    )

    # --------------------------------------------------------
    # Remove duplicate recommendations.
    # --------------------------------------------------------

    results["_title_key"] = (
        results["title"]
        .map(clean)
        .str.casefold()
        .str.strip()
    )

    if "company_name" in results.columns:

        results["_company_key"] = (
            results["company_name"]
            .map(clean)
            .str.casefold()
            .str.strip()
        )

        results = results.drop_duplicates(
            subset=[
                "_title_key",
                "_company_key",
            ],
            keep="first",
        )

    else:

        results = results.drop_duplicates(
            subset=["_title_key"],
            keep="first",
        )

    # Select requested number of recommendations.

    results = results.head(top_k)

    # --------------------------------------------------------
    # Select output columns.
    # --------------------------------------------------------

    output_columns = [
        column
        for column in output_columns
        if column in results.columns
    ]

    return results[
        output_columns
    ].reset_index(drop=True)


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 75)

    print(
        "CAREERINTEL | ADAPTIVE HYBRID "
        "JOB RECOMMENDATION ENGINE"
    )

    print("=" * 75)

    # Example candidate profile.

    profile = (
        "Aspiring Data Scientist with knowledge of "
        "Python, SQL, machine learning, statistics, "
        "data analysis, pandas, and data visualization. "
        "Interested in predictive modeling and "
        "business intelligence."
    )

    skills = [
        "Python",
        "SQL",
        "Machine Learning",
        "Statistics",
        "Data Analysis",
        "Pandas",
        "Data Visualization",
    ]

    # --------------------------------------------------------
    # Generate recommendations.
    # --------------------------------------------------------

    recommendations = recommend_jobs(
        profile=profile,
        preferred_skills=skills,
        top_k=10,
        min_similarity=0.0,
        target_role="Data Scientist",
        experience_level="Fresher",
    )

    # --------------------------------------------------------
    # Save recommendations.
    # --------------------------------------------------------

    output_file = (
        OUTPUT_DIR
        / "semantic_recommendations.csv"
    )

    recommendations.to_csv(
        output_file,
        index=False,
    )

    print("\n" + "=" * 75)

    print("RECOMMENDATION RESULTS")

    print("=" * 75)

    print(
        "Recommendations generated:",
        len(recommendations),
    )

    print(
        f"Saved to: {output_file.relative_to(ROOT)}"
    )

    # --------------------------------------------------------
    # Display recommendations.
    # --------------------------------------------------------

    if not recommendations.empty:

        print(
            "\n=== TOP ADAPTIVE HYBRID RECOMMENDATIONS ==="
        )

        display_columns = [
            "title",
            "company_name",
            "matching_skills",
            "semantic_score",
            "tfidf_score",
            "skill_coverage",
            "graph_skill_coverage",
            "graph_available",
            "recommendation_score",
        ]

        display_columns = [
            column
            for column in display_columns
            if column in recommendations.columns
        ]

        print(
            recommendations[display_columns]
            .to_string(index=False)
        )

        # ----------------------------------------------------
        # Skill match validation.
        # ----------------------------------------------------

        print("\n" + "=" * 75)

        print("SKILL MATCH VALIDATION")

        print("=" * 75)

        positive_coverage = int(
            (
                recommendations["skill_coverage"] > 0
            ).sum()
        )

        print(
            "Recommendations with positive skill coverage:",
            f"{positive_coverage}/{len(recommendations)}",
        )

        print(
            "Mean semantic similarity:",
            round(
                recommendations[
                    "semantic_score"
                ].mean(),
                4,
            ),
        )

        print(
            "Mean TF-IDF similarity:",
            round(
                recommendations[
                    "tfidf_score"
                ].mean(),
                4,
            ),
        )

        print(
            "Mean skill coverage:",
            round(
                recommendations[
                    "skill_coverage"
                ].mean(),
                4,
            ),
        )

        print(
            "Mean recommendation score:",
            round(
                recommendations[
                    "recommendation_score"
                ].mean(),
                4,
            ),
        )

        # ----------------------------------------------------
        # Knowledge graph validation.
        # ----------------------------------------------------

        print("\n" + "=" * 75)

        print("KNOWLEDGE GRAPH VALIDATION")

        print("=" * 75)

        graph_available_count = int(
            recommendations[
                "graph_available"
            ].sum()
        )

        graph_positive_count = int(
            (
                recommendations[
                    "graph_skill_coverage"
                ] > 0
            ).sum()
        )

        print(
            "Recommendations with graph data:",
            f"{graph_available_count}/{len(recommendations)}",
        )

        print(
            "Recommendations with graph skill matches:",
            f"{graph_positive_count}/{len(recommendations)}",
        )

        print(
            "Recommendations using adaptive fallback:",
            len(recommendations) - graph_available_count,
        )

        print(
            "Mean graph skill coverage:",
            round(
                recommendations[
                    "graph_skill_coverage"
                ].mean(),
                4,
            ),
        )

        # ----------------------------------------------------
        # Adaptive scoring validation.
        # ----------------------------------------------------

        print("\n" + "=" * 75)

        print("ADAPTIVE HYBRID SCORING VALIDATION")

        print("=" * 75)

        base_scores = (
            SEMANTIC_WEIGHT
            * recommendations["semantic_score"]

            + SKILL_WEIGHT
            * recommendations["skill_coverage"]

            + TFIDF_WEIGHT
            * recommendations["tfidf_score"]
        )

        base_weight = (
            SEMANTIC_WEIGHT
            + SKILL_WEIGHT
            + TFIDF_WEIGHT
        )

        expected_scores = np.where(
            recommendations["graph_available"],

            (
                base_scores
                + GRAPH_WEIGHT
                * recommendations["graph_skill_coverage"]
            ) / (
                base_weight + GRAPH_WEIGHT
            ),

            base_scores / base_weight,
        )

        valid_scores = np.isclose(
            expected_scores,
            recommendations["recommendation_score"],
            atol=1e-6,
            rtol=0.0,
        )

        print(
            "Adaptive scoring tests passed:",
            f"{int(valid_scores.sum())}/{len(recommendations)}",
        )

        # ----------------------------------------------------
        # Show individual skill matches.
        # ----------------------------------------------------

        matched_jobs = recommendations[
            recommendations["skill_coverage"] > 0
        ]

        print(
            "\n=== JOBS WITH PROFILE SKILL MATCHES ==="
        )

        if matched_jobs.empty:

            print(
                "No recommended jobs matched "
                "the supplied profile skills."
            )

        else:

            for _, row in matched_jobs.iterrows():

                print(
                    f"\nJob: {row['title']}"
                )

                print(
                    f"Company: {row['company_name']}"
                )

                print(
                    f"Matching skills: "
                    f"{row['matching_skills']}"
                )

                print(
                    f"Skill coverage: "
                    f"{row['skill_coverage']:.2%}"
                )

                print(
                    "Knowledge graph available:",
                    bool(row["graph_available"]),
                )

                print(
                    f"Recommendation score: "
                    f"{row['recommendation_score']:.2%}"
                )

                if row["graph_available"]:

                    print(
                        "Scoring mode: "
                        "Full hybrid ranking"
                    )

                else:

                    print(
                        "Scoring mode: "
                        "Adaptive fallback ranking"
                    )

    else:

        print(
            "No recommendations were returned. "
            "Check the candidate profile, filters, "
            "and similarity threshold."
        )

    print("\nExecution completed.")
