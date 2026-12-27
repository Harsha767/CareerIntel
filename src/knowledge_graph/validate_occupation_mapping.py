
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

JOBS_DIR = PROCESSED_DIR / "jobs"
ONET_DIR = PROCESSED_DIR / "onet"

INPUT_FILE = JOBS_DIR / "jobs_unified_onet_mapping.csv"

OCCUPATION_FILE = ONET_DIR / "occupation_master.csv"

TITLE_MAPPING_FILE = (
    ONET_DIR / "job_title_occupation_mapping.csv"
)

VALIDATED_OUTPUT = (
    JOBS_DIR / "jobs_validated_onet_mapping.csv"
)

REJECTED_OUTPUT = (
    JOBS_DIR / "jobs_rejected_onet_mapping.csv"
)

AUDIT_OUTPUT = (
    JOBS_DIR / "occupation_mapping_validation_audit.csv"
)

MODEL_NAME = "all-MiniLM-L6-v2"

BATCH_SIZE = 64

# Provisional validation thresholds.
# These must be calibrated using manually reviewed mappings.

MIN_CONTEXT_SCORE = 0.25
MIN_TITLE_SCORE = 0.55
MIN_LEXICAL_SCORE = 0.75

STRONG_TITLE_SCORE = 0.80
STRONG_CONTEXT_SCORE = 0.40

MIN_OCCUPATION_MARGIN = 0.03


# ============================================================
# TEXT UTILITIES
# ============================================================

def clean_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_title(value):

    text = clean_text(value)

    text = unicodedata.normalize(
        "NFKC",
        text
    ).casefold()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def simplify_title(value):

    text = normalize_title(value)

    text = re.sub(
        r"\b("
        r"senior|sr|junior|jr|"
        r"entry level|associate|"
        r"ii|iii|iv|i"
        r")\b",
        " ",
        text
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def normalize_code(value):

    text = clean_text(value)

    if "." in text:

        left, right = text.split(".", 1)

        return f"{left}.{right.zfill(2)}"

    return text


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    jobs = pd.read_csv(
        INPUT_FILE,
        low_memory=False
    )

    occupations = pd.read_csv(
        OCCUPATION_FILE,
        low_memory=False
    )

    aliases = pd.read_csv(
        TITLE_MAPPING_FILE,
        low_memory=False
    )

    for df in [jobs, occupations, aliases]:

        df["onet_soc_code"] = (
            df["onet_soc_code"]
            .apply(normalize_code)
        )

    assert jobs["job_id"].is_unique

    assert occupations[
        "onet_soc_code"
    ].is_unique

    print("Input mappings:", len(jobs))
    print("Occupations:", len(occupations))
    print("Alternative titles:", len(aliases))

    return jobs, occupations, aliases


# ============================================================
# BUILD TITLE LOOKUPS
# ============================================================

def build_title_lookups(occupations, aliases):

    title_to_codes = {}

    code_to_titles = {}

    def register_title(code, title):

        normalized = normalize_title(title)

        if not normalized or not code:
            return

        title_to_codes.setdefault(
            normalized,
            set()
        ).add(code)

        code_to_titles.setdefault(
            code,
            set()
        ).add(normalized)

    for row in occupations.itertuples(index=False):

        register_title(
            row.onet_soc_code,
            row.occupation_title
        )

    for row in aliases.itertuples(index=False):

        register_title(
            row.onet_soc_code,
            row.job_title
        )

        register_title(
            row.onet_soc_code,
            row.short_title
        )

    return title_to_codes, code_to_titles


# ============================================================
# ROLE CONSISTENCY
# ============================================================

def detect_role_conflict(job_title, occupation_title):

    job = normalize_title(job_title)

    occupation = normalize_title(
        occupation_title
    )

    management_pattern = (
        r"\b(manager|managers|"
        r"supervisor|supervisors|"
        r"director|directors|"
        r"executive|executives)\b"
    )

    assistant_pattern = (
        r"\b(assistant|assistants|"
        r"aide|aides)\b"
    )

    job_management = bool(
        re.search(management_pattern, job)
    )

    occupation_management = bool(
        re.search(
            management_pattern,
            occupation
        )
    )

    job_assistant = bool(
        re.search(assistant_pattern, job)
    )

    occupation_assistant = bool(
        re.search(
            assistant_pattern,
            occupation
        )
    )

    if occupation_management and not job_management:

        return "management_role_mismatch"

    if job_management and not occupation_management:

        return "management_role_mismatch"

    if job_assistant != occupation_assistant:

        return "assistant_role_mismatch"

    # Prevent generic AI engineering titles from being
    # assigned to unrelated traditional engineering fields.

    ai_role = bool(
        re.search(
            r"\b(ai|artificial intelligence|"
            r"machine learning)\b",
            job
        )
    )

    unrelated_engineering = bool(
        re.search(
            r"\b(civil|petroleum|"
            r"chemical|mechanical|mining)\b",
            occupation
        )
    )

    if ai_role and unrelated_engineering:

        return "engineering_domain_mismatch"

    return ""


# ============================================================
# LEXICAL TITLE VALIDATION
# ============================================================

def calculate_lexical_score(
    job_title,
    occupation_title,
    alternative_titles
):

    job = simplify_title(job_title)

    if not job:
        return 0.0

    candidates = set(alternative_titles)

    candidates.add(
        normalize_title(occupation_title)
    )

    best_score = 0.0

    for candidate in candidates:

        candidate = simplify_title(candidate)

        if not candidate:
            continue

        ratio = fuzz.ratio(
            job,
            candidate
        )

        sorted_ratio = fuzz.token_sort_ratio(
            job,
            candidate
        )

        score = max(
            ratio,
            sorted_ratio
        ) / 100

        best_score = max(
            best_score,
            score
        )

    return best_score


# ============================================================
# BUILD JOB CONTEXT
# ============================================================

def build_job_context(row):

    parts = []

    for column in [
        "responsibilities",
        "job_description",
        "minimum_qualifications",
        "skills_required",
        "job_text",
    ]:

        value = clean_text(
            row.get(column, "")
        )

        if value and value not in parts:

            parts.append(value)

    return " ".join(parts)


# ============================================================
# SEMANTIC EMBEDDINGS
# ============================================================

def encode_texts(model, texts):

    return model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )


def calculate_semantic_evidence(
    jobs,
    occupations
):

    print("\nLoading Sentence Transformer...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    occupation_titles = (
        occupations["occupation_title"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    occupation_contexts = (
        occupations["occupation_title"]
        .fillna("")
        + ". "
        + occupations["occupation_description"]
        .fillna("")
    ).tolist()

    job_titles = (
        jobs["title"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    job_contexts = jobs.apply(
        build_job_context,
        axis=1
    ).tolist()

    # Encode several chunks to reduce the effect
    # of the model's input-length limitation.

    context_chunks = []

    context_owners = []

    for index, context in enumerate(job_contexts):

        words = context.split()

        if not words:
            continue

        chunks = [
            " ".join(words[start:start + 120])
            for start in range(
                0,
                min(len(words), 480),
                120
            )
        ]

        for chunk in chunks:

            context_chunks.append(chunk)
            context_owners.append(index)

    print("\nEncoding occupation titles...")

    occupation_title_embeddings = encode_texts(
        model,
        occupation_titles
    )

    print("\nEncoding occupation descriptions...")

    occupation_context_embeddings = encode_texts(
        model,
        occupation_contexts
    )

    print("\nEncoding job titles...")

    job_title_embeddings = encode_texts(
        model,
        job_titles
    )

    print("\nEncoding job context...")

    job_context_embeddings = np.zeros(
        (
            len(jobs),
            occupation_context_embeddings.shape[1]
        ),
        dtype=np.float32
    )

    if context_chunks:

        chunk_embeddings = encode_texts(
            model,
            context_chunks
        )

        for index, embedding in zip(
            context_owners,
            chunk_embeddings
        ):

            job_context_embeddings[index] += embedding

    norms = np.linalg.norm(
        job_context_embeddings,
        axis=1,
        keepdims=True
    )

    job_context_embeddings = np.divide(
        job_context_embeddings,
        norms,
        out=np.zeros_like(
            job_context_embeddings
        ),
        where=norms > 0
    )

    print("\nCalculating occupation evidence...")

    title_matrix = (
        job_title_embeddings
        @ occupation_title_embeddings.T
    )

    context_matrix = (
        job_context_embeddings
        @ occupation_context_embeddings.T
    )

    title_matrix = np.clip(
        title_matrix,
        0,
        1
    )

    context_matrix = np.clip(
        context_matrix,
        0,
        1
    )

    combined_matrix = (
        0.50 * title_matrix
        + 0.50 * context_matrix
    )

    return (
        title_matrix,
        context_matrix,
        combined_matrix
    )


# ============================================================
# VALIDATE INDIVIDUAL MAPPINGS
# ============================================================

def validate_mappings(
    jobs,
    occupations,
    title_to_codes,
    code_to_titles,
    title_matrix,
    context_matrix,
    combined_matrix
):

    occupation_indices = {
        code: index
        for index, code in enumerate(
            occupations["onet_soc_code"]
        )
    }

    occupation_names = dict(
        zip(
            occupations["onet_soc_code"],
            occupations["occupation_title"]
        )
    )

    results = []

    for index, row in jobs.iterrows():

        code = row["onet_soc_code"]

        job_title = clean_text(
            row["title"]
        )

        occupation_title = occupation_names.get(
            code,
            ""
        )

        record = row.to_dict()

        record.update({
            "title_similarity": 0.0,
            "context_similarity": 0.0,
            "lexical_similarity": 0.0,
            "validation_score": 0.0,
            "occupation_margin": 0.0,
            "alternative_occupation_code": "",
            "alternative_occupation_title": "",
            "ambiguous_title": False,
            "validation_status": "rejected",
            "validation_reason": "",
        })

        if code not in occupation_indices:

            record["validation_reason"] = (
                "invalid_occupation_code"
            )

            results.append(record)
            continue

        occupation_index = occupation_indices[code]

        title_score = float(
            title_matrix[index, occupation_index]
        )

        context_score = float(
            context_matrix[index, occupation_index]
        )

        lexical_score = calculate_lexical_score(
            job_title,
            occupation_title,
            code_to_titles.get(code, set())
        )

        assigned_score = float(
            combined_matrix[
                index,
                occupation_index
            ]
        )

        alternative_scores = (
            combined_matrix[index].copy()
        )

        alternative_scores[
            occupation_index
        ] = -np.inf

        alternative_index = int(
            np.argmax(alternative_scores)
        )

        alternative_score = float(
            alternative_scores[alternative_index]
        )

        margin = (
            assigned_score - alternative_score
        )

        alternative_code = occupations.iloc[
            alternative_index
        ]["onet_soc_code"]

        normalized = normalize_title(
            job_title
        )

        matching_codes = title_to_codes.get(
            normalized,
            set()
        )

        ambiguous = len(matching_codes) > 1

        role_conflict = detect_role_conflict(
            job_title,
            occupation_title
        )

        validation_score = (
            0.35 * title_score
            + 0.40 * context_score
            + 0.25 * lexical_score
        )

        record.update({
            "title_similarity": title_score,
            "context_similarity": context_score,
            "lexical_similarity": lexical_score,
            "validation_score": validation_score,
            "occupation_margin": margin,
            "alternative_occupation_code":
                alternative_code,
            "alternative_occupation_title":
                occupation_names[alternative_code],
            "ambiguous_title": ambiguous,
        })

        # Rule 1: Reject incompatible role levels.

        if role_conflict:

            reason = role_conflict

        # Rule 2: Require contextual evidence.

        elif context_score < MIN_CONTEXT_SCORE:

            reason = "weak_occupation_context"

        # Rule 3: Require title evidence.

        elif (
            title_score < MIN_TITLE_SCORE
            and lexical_score < MIN_LEXICAL_SCORE
        ):

            reason = "weak_title_consistency"

        # Rule 4: Resolve ambiguous alternative titles
        # conservatively.

        elif (
            ambiguous
            and margin < MIN_OCCUPATION_MARGIN
        ):

            reason = "ambiguous_occupation_title"

        # Rule 5: Reject assignments when a competing
        # occupation has substantially stronger evidence.

        elif margin < -MIN_OCCUPATION_MARGIN:

            reason = "stronger_alternative_occupation"

        # Rule 6: Accept strong lexical and contextual
        # agreement.

        elif (
            lexical_score >= MIN_LEXICAL_SCORE
            and title_score >= MIN_TITLE_SCORE
        ):

            reason = "title_and_context_agreement"

            record["validation_status"] = (
                "accepted"
            )

        # Rule 7: Accept strong semantic agreement.

        elif (
            title_score >= STRONG_TITLE_SCORE
            and context_score >= STRONG_CONTEXT_SCORE
        ):

            reason = "strong_semantic_agreement"

            record["validation_status"] = (
                "accepted"
            )

        else:

            reason = "insufficient_combined_evidence"

        record["validation_reason"] = reason

        results.append(record)

    return pd.DataFrame(results)


# ============================================================
# SAVE AND REPORT
# ============================================================

def save_results(results):

    accepted = results[
        results["validation_status"] == "accepted"
    ].copy()

    rejected = results[
        results["validation_status"] == "rejected"
    ].copy()

    assert results["job_id"].is_unique

    assert len(results) == (
        len(accepted) + len(rejected)
    )

    assert accepted[
        "onet_soc_code"
    ].notna().all()

    assert not accepted["job_id"].isin(
        rejected["job_id"]
    ).any()

    assert results[
        "validation_score"
    ].between(0, 1).all()

    accepted.to_csv(
        VALIDATED_OUTPUT,
        index=False
    )

    rejected.to_csv(
        REJECTED_OUTPUT,
        index=False
    )

    results.to_csv(
        AUDIT_OUTPUT,
        index=False
    )

    print("\n" + "=" * 65)
    print("OCCUPATION MAPPING VALIDATION SUMMARY")
    print("=" * 65)

    print("\nOriginal mappings:", len(results))

    print("Accepted mappings:", len(accepted))

    print("Rejected mappings:", len(rejected))

    total_jobs = len(
        pd.read_csv(
            JOBS_DIR / "jobs_with_normalized_skills.csv",
            usecols=["title"]
        )
    )

    print(
        "Validated mapping coverage:",
        round(len(accepted) / total_jobs * 100, 2),
        "%"
    )

    print("\n=== VALIDATION BY MATCH METHOD ===\n")

    print(
        pd.crosstab(
            results["match_method"],
            results["validation_status"]
        ).to_string()
    )

    print("\n=== VALIDATION REASONS ===\n")

    print(
        results["validation_reason"]
        .value_counts()
        .to_string()
    )

    print("\n=== ACCEPTED MAPPING SAMPLES ===\n")

    columns = [
        "title",
        "onet_occupation_title",
        "validation_score",
        "validation_reason",
    ]

    print(
        accepted[columns]
        .drop_duplicates()
        .head(15)
        .to_string(index=False)
    )

    print("\n=== REJECTED MAPPING SAMPLES ===\n")

    print(
        rejected[columns]
        .drop_duplicates()
        .head(15)
        .to_string(index=False)
    )

    print("\n=== DATA SCIENCE MAPPING AUDIT ===\n")

    related = results[
        results["title"]
        .fillna("")
        .str.contains(
            r"data scientist|data analyst|"
            r"data engineer|ai engineer|"
            r"machine learning|business intelligence",
            case=False,
            regex=True
        )
    ]

    print(
        related[
            [
                "title",
                "onet_occupation_title",
                "validation_status",
                "validation_reason",
            ]
        ]
        .drop_duplicates()
        .to_string(index=False)
    )

    print("\nSaved accepted mappings:", VALIDATED_OUTPUT)

    print("Saved rejected mappings:", REJECTED_OUTPUT)

    print("Saved full audit:", AUDIT_OUTPUT)

    print("\nIntegrity validation completed successfully.")


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("CAREERINTEL OCCUPATION MAPPING VALIDATOR")
    print("=" * 65 + "\n")

    jobs, occupations, aliases = load_data()

    jobs = jobs.reset_index(drop=True)

    occupations = occupations.reset_index(drop=True)

    title_to_codes, code_to_titles = (
        build_title_lookups(
            occupations,
            aliases
        )
    )

    (
        title_matrix,
        context_matrix,
        combined_matrix
    ) = calculate_semantic_evidence(
        jobs,
        occupations
    )

    results = validate_mappings(
        jobs,
        occupations,
        title_to_codes,
        code_to_titles,
        title_matrix,
        context_matrix,
        combined_matrix
    )

    save_results(results)


if __name__ == "__main__":

    main()
