
"""CareerIntel December four-model ranking evaluation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.careerintel.eval.metrics import (
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.recommendation.semantic_recommender import (
    GRAPH_WEIGHT,
    MODEL,
    SEMANTIC_WEIGHT,
    SKILL_WEIGHT,
    TFIDF_WEIGHT,
    calculate_graph_skill_matches,
    calculate_skill_matches,
    get_job_embeddings,
    load_jobs,
    normalize_technical_skill,
)

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT
    / "data/processed/evaluation"
    / "december_relevance_review_ai_provisional.csv"
)

OUTPUT = (
    ROOT
    / "results"
    / "four_model_comparison_december"
)

MODEL_NAMES = [
    "A_tfidf",
    "B_semantic",
    "C_hybrid_without_graph",
    "D_adaptive_graph_hybrid",
]

METRIC_COLUMNS = [
    "precision_at_5",
    "precision_at_10",
    "recall_at_5",
    "recall_at_10",
    "ndcg_at_5",
    "ndcg_at_10",
    "mrr",
]


def normalize_text(value):
    """Normalize text for source identity checks."""

    if pd.isna(value):
        return ""

    return " ".join(str(value).casefold().split())


def validate_metrics():
    """Validate existing metrics using known examples."""

    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "d"}

    gains = {
        "a": 0,
        "b": 1,
        "c": 0,
        "d": 1,
    }

    assert np.isclose(
        precision_at_k(ranked, relevant, 2),
        0.5,
    )

    assert np.isclose(
        recall_at_k(ranked, relevant, 2),
        0.5,
    )

    assert np.isclose(
        mrr(ranked, relevant),
        0.5,
    )

    expected_ndcg = (
        1 / np.log2(3)
        + 1 / np.log2(5)
    ) / (
        1 + 1 / np.log2(3)
    )

    assert np.isclose(
        ndcg_at_k(ranked, gains, 4),
        expected_ndcg,
    )

    assert recall_at_k(ranked, set(), 2) == 0
    assert mrr(ranked, set()) == 0
    assert ndcg_at_k(ranked, {}, 2) == 0

    print("PASS | Ranking metric validation: 7/7")


def load_evaluation():
    """Load and validate the frozen relevance benchmark."""

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    evaluation = pd.read_csv(INPUT)

    required = {
        "review_id",
        "user_id",
        "profile_text",
        "profile_skills",
        "job_id",
        "job_title",
        "company_name",
        "job_text",
        "career_relevant",
        "review_confidence",
        "reviewer_id",
    }

    missing = required - set(evaluation.columns)

    if missing:
        raise ValueError(
            f"Missing evaluation columns: {sorted(missing)}"
        )

    assert len(evaluation) == 180
    assert evaluation["user_id"].nunique() == 3
    assert evaluation["review_id"].is_unique

    assert not evaluation.duplicated(
        ["user_id", "job_id"]
    ).any()

    assert evaluation.groupby(
        "user_id"
    ).size().eq(60).all()

    assert evaluation["career_relevant"].isin(
        [0, 1]
    ).all()

    assert evaluation["reviewer_id"].eq(
        "ChatGPT_AI_provisional"
    ).all()

    evaluation["career_relevant"] = (
        evaluation["career_relevant"].astype(int)
    )

    print("PASS | Frozen benchmark validation")

    return evaluation


def validate_source_alignment(evaluation, jobs):
    """Check that every benchmark job matches production."""

    assert jobs["job_id"].is_unique

    lookup = jobs.set_index("job_id")

    missing_ids = (
        set(evaluation["job_id"])
        - set(lookup.index)
    )

    if missing_ids:
        raise ValueError(
            f"Missing production job IDs: {missing_ids}"
        )

    aligned = lookup.loc[
        evaluation["job_id"].tolist()
    ].reset_index()

    comparisons = [
        ("job_title", "title"),
        ("company_name", "company_name"),
        ("job_text", "job_text"),
    ]

    for review_column, production_column in comparisons:

        expected = evaluation[
            review_column
        ].map(normalize_text).tolist()

        actual = aligned[
            production_column
        ].map(normalize_text).tolist()

        if expected != actual:
            raise ValueError(
                "Source identity mismatch in "
                f"{review_column}"
            )

    print("PASS | All 180 pairs aligned by stable job ID")


def validate_scores(scores, expected_length):
    """Check score shape, finite values and range."""

    scores = np.asarray(scores, dtype=float)

    assert scores.shape == (expected_length,)
    assert np.isfinite(scores).all()
    assert (scores >= -1e-8).all()
    assert (scores <= 1.0 + 1e-8).all()


def main():

    print("=" * 75)
    print("CAREERINTEL | DECEMBER FOUR-MODEL COMPARISON")
    print("=" * 75)

    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(
            f"Results already exist: {OUTPUT}"
        )

    validate_metrics()

    evaluation = load_evaluation()

    jobs = load_jobs().reset_index(drop=True)

    validate_source_alignment(evaluation, jobs)

    # Load embeddings for the complete production dataset.
    # Do not pass the small evaluation pool to the cache.

    embeddings = get_job_embeddings(jobs)

    assert embeddings.shape[0] == len(jobs)
    assert np.isfinite(embeddings).all()

    jobs["_embedding_index"] = np.arange(
        len(jobs),
        dtype=int,
    )

    job_lookup = jobs.set_index("job_id")

    # Fit TF-IDF on the complete production corpus.
    # This avoids fitting a different vocabulary for each
    # small evaluation candidate pool.

    print("\nFitting production-corpus TF-IDF...")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=100000,
        sublinear_tf=True,
    )

    job_tfidf = vectorizer.fit_transform(
        jobs["search_text"]
    )

    ranked_records = []
    metric_records = []
    component_records = []
    graph_records = []

    base_weight = (
        SEMANTIC_WEIGHT
        + SKILL_WEIGHT
        + TFIDF_WEIGHT
    )

    for user_id, group in evaluation.groupby(
        "user_id",
        sort=True,
    ):

        group = group.reset_index(drop=True)

        assert group["profile_text"].nunique() == 1
        assert group["profile_skills"].nunique() == 1

        profile = str(
            group["profile_text"].iloc[0]
        ).strip()

        raw_skills = str(
            group["profile_skills"].iloc[0]
        ).split(",")

        user_skills = {
            skill
            for item in raw_skills
            if (
                skill := normalize_technical_skill(item)
            )
        }

        assert user_skills

        candidate_jobs = job_lookup.loc[
            group["job_id"].tolist()
        ].reset_index()

        assert candidate_jobs["job_id"].tolist() == (
            group["job_id"].tolist()
        )

        indices = candidate_jobs[
            "_embedding_index"
        ].to_numpy(dtype=int)

        candidate_embeddings = embeddings[indices]

        # Model B: semantic similarity.

        profile_embedding = MODEL.encode(
            [profile],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        semantic = np.clip(
            cosine_similarity(
                profile_embedding,
                candidate_embeddings,
            ).ravel(),
            0.0,
            1.0,
        )

        # Model A: TF-IDF similarity.
        # Same query construction as production,
        # with no explicit target-role filter.

        enhanced_profile = " ".join([
            profile,
            " ".join(sorted(user_skills)),
        ])

        profile_tfidf = vectorizer.transform(
            [enhanced_profile]
        )

        tfidf = cosine_similarity(
            profile_tfidf,
            job_tfidf[indices],
        ).ravel()

        # Production direct technical skill matching.

        direct, direct_matches = (
            calculate_skill_matches(
                candidate_jobs,
                user_skills,
            )
        )

        # Production graph matching.
        # No evaluation-specific occupation remapping.

        graph, graph_matches, graph_available = (
            calculate_graph_skill_matches(
                candidate_jobs,
                user_skills,
                return_availability=True,
            )
        )

        graph_available = np.asarray(
            graph_available,
            dtype=bool,
        )

        # Model C: normalized hybrid without graph.

        base_scores = (
            SEMANTIC_WEIGHT * semantic
            + SKILL_WEIGHT * direct
            + TFIDF_WEIGHT * tfidf
        )

        hybrid_without_graph = (
            base_scores / base_weight
        )

        # Model D: production adaptive graph hybrid.

        adaptive_hybrid = np.where(
            graph_available,
            (
                base_scores
                + GRAPH_WEIGHT * graph
            ) / (
                base_weight + GRAPH_WEIGHT
            ),
            hybrid_without_graph,
        )

        scores = {
            "A_tfidf": tfidf,
            "B_semantic": semantic,
            "C_hybrid_without_graph": (
                hybrid_without_graph
            ),
            "D_adaptive_graph_hybrid": (
                adaptive_hybrid
            ),
        }

        for values in [
            semantic,
            tfidf,
            direct,
            graph,
            hybrid_without_graph,
            adaptive_hybrid,
        ]:
            validate_scores(values, len(group))

        assert graph_available.shape == (len(group),)

        assert np.allclose(
            graph[~graph_available],
            0.0,
        )

        # Graph-unavailable jobs must have identical
        # Model C and Model D scores.

        assert np.allclose(
            adaptive_hybrid[~graph_available],
            hybrid_without_graph[~graph_available],
            atol=1e-8,
            rtol=0.0,
        )

        components = group[[
            "review_id",
            "user_id",
            "job_id",
            "job_title",
            "company_name",
            "career_relevant",
            "review_confidence",
        ]].copy()

        components["semantic_score"] = semantic
        components["tfidf_score"] = tfidf
        components["direct_skill_coverage"] = direct
        components["graph_skill_coverage"] = graph
        components["graph_available"] = graph_available

        components["direct_matching_skills"] = (
            direct_matches
        )

        components["graph_matching_skills"] = (
            graph_matches
        )

        components["hybrid_without_graph"] = (
            hybrid_without_graph
        )

        components["adaptive_graph_hybrid"] = (
            adaptive_hybrid
        )

        components["graph_score_delta"] = (
            adaptive_hybrid - hybrid_without_graph
        )

        component_records.append(components)

        relevant = set(
            group.loc[
                group["career_relevant"] == 1,
                "job_id",
            ]
        )

        gains = dict(zip(
            group["job_id"],
            group["career_relevant"],
        ))

        for model_name, model_scores in scores.items():

            ranked = components.copy()

            ranked["model"] = model_name
            ranked["model_score"] = model_scores

            # Common deterministic tie-breaking.
            # No relevance labels are used in sorting.

            ranked = ranked.sort_values(
                ["model_score", "job_id"],
                ascending=[False, True],
            ).reset_index(drop=True)

            ranked["rank"] = np.arange(
                1,
                len(ranked) + 1,
            )

            ranked_ids = ranked["job_id"].tolist()

            assert len(ranked_ids) == 60
            assert len(set(ranked_ids)) == 60

            ranked_records.append(ranked)

            record = {
                "model": model_name,
                "user_id": user_id,
                "candidate_count": len(ranked),
                "relevant_candidates": len(relevant),
                "label_type": "AI_provisional",
                "human_verified": False,
            }

            for k in [5, 10]:

                record[f"precision_at_{k}"] = (
                    precision_at_k(
                        ranked_ids,
                        relevant,
                        k,
                    )
                )

                record[f"recall_at_{k}"] = (
                    recall_at_k(
                        ranked_ids,
                        relevant,
                        k,
                    )
                )

                record[f"ndcg_at_{k}"] = (
                    ndcg_at_k(
                        ranked_ids,
                        gains,
                        k,
                    )
                )

            record["mrr"] = mrr(
                ranked_ids,
                relevant,
            )

            metric_records.append(record)

        graph_records.append({
            "user_id": user_id,
            "candidate_count": len(group),
            "graph_available_count": int(
                graph_available.sum()
            ),
            "graph_unavailable_count": int(
                (~graph_available).sum()
            ),
            "positive_graph_matches": int(
                (graph > 0).sum()
            ),
            "graph_coverage_percent": float(
                graph_available.mean() * 100
            ),
            "graph_score_increased": int(
                (
                    adaptive_hybrid
                    > hybrid_without_graph + 1e-8
                ).sum()
            ),
            "graph_score_decreased": int(
                (
                    adaptive_hybrid
                    < hybrid_without_graph - 1e-8
                ).sum()
            ),
        })

        print(
            f"\nPASS | {user_id}: "
            f"{len(group)} candidates, "
            f"{len(relevant)} relevant, "
            f"{graph_available.sum()} graph-enabled"
        )

    ranked_df = pd.concat(
        ranked_records,
        ignore_index=True,
    )

    components_df = pd.concat(
        component_records,
        ignore_index=True,
    )

    metrics_df = pd.DataFrame(metric_records)

    graph_df = pd.DataFrame(graph_records)

    summary = (
        metrics_df.groupby(
            "model",
            sort=False,
        )[METRIC_COLUMNS]
        .mean()
        .reset_index()
    )

    summary["profiles_evaluated"] = 3
    summary["evaluation_pairs"] = 180
    summary["label_type"] = "AI_provisional"
    summary["human_verified"] = False

    # Compare Model D against Model C to isolate
    # the contribution of graph-enabled scoring.

    without_graph = (
        metrics_df[
            metrics_df["model"]
            == "C_hybrid_without_graph"
        ].set_index("user_id")
    )

    with_graph = (
        metrics_df[
            metrics_df["model"]
            == "D_adaptive_graph_hybrid"
        ].set_index("user_id")
    )

    ablation = pd.DataFrame(
        index=without_graph.index
    )

    for metric in METRIC_COLUMNS:

        ablation[f"without_graph_{metric}"] = (
            without_graph[metric]
        )

        ablation[f"with_graph_{metric}"] = (
            with_graph[metric]
        )

        ablation[f"delta_{metric}"] = (
            with_graph[metric]
            - without_graph[metric]
        )

    ablation.loc["MACRO_AVERAGE"] = (
        ablation.mean()
    )

    ablation = ablation.reset_index()

    # Final experiment integrity checks.

    checks = {
        "720 ranked model-job pairs": (
            len(ranked_df) == 720
        ),
        "180 component records": (
            len(components_df) == 180
        ),
        "12 profile-model metric records": (
            len(metrics_df) == 12
        ),
        "4 model summaries": (
            len(summary) == 4
        ),
        "3 graph coverage records": (
            len(graph_df) == 3
        ),
        "No duplicate model-profile-job pairs": (
            not ranked_df.duplicated(
                ["model", "user_id", "job_id"]
            ).any()
        ),
        "All models evaluate 60 jobs per profile": (
            ranked_df.groupby(
                ["model", "user_id"]
            ).size().eq(60).all()
        ),
        "All metric values are finite": (
            np.isfinite(
                metrics_df[
                    METRIC_COLUMNS
                ].to_numpy()
            ).all()
        ),
        "All metrics between zero and one": (
            metrics_df[METRIC_COLUMNS]
            .ge(0).all().all()
            and metrics_df[METRIC_COLUMNS]
            .le(1 + 1e-8).all().all()
        ),
        "Graph fallback equals non-graph hybrid": (
            np.allclose(
                components_df.loc[
                    ~components_df["graph_available"],
                    "graph_score_delta",
                ],
                0.0,
                atol=1e-8,
            )
        ),
    }

    print("\n=== EXPERIMENT INTEGRITY CHECKS ===")

    for name, passed in checks.items():
        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    assert all(checks.values()), (
        "Experiment integrity validation failed."
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    ranked_df.to_csv(
        OUTPUT / "ranked_candidates.csv",
        index=False,
    )

    components_df.to_csv(
        OUTPUT / "component_scores.csv",
        index=False,
    )

    metrics_df.to_csv(
        OUTPUT / "metrics_by_profile.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT / "model_comparison_summary.csv",
        index=False,
    )

    graph_df.to_csv(
        OUTPUT / "graph_coverage_by_profile.csv",
        index=False,
    )

    ablation.to_csv(
        OUTPUT / "graph_ablation_results.csv",
        index=False,
    )

    metadata = {
        "experiment": "December four-model comparison",
        "benchmark": str(INPUT.relative_to(ROOT)),
        "profiles": 3,
        "evaluation_pairs": 180,
        "production_jobs": len(jobs),
        "label_source": "ChatGPT_AI_provisional",
        "human_verified": False,
        "evaluation_type": "controlled_candidate_ranking",
        "tfidf_fit": "full_production_corpus",
        "graph_mapping": "production_stable_job_ids",
        "production_filters_applied": False,
        "tie_breaker": "job_id_ascending",
        "recall_scope": "labeled_candidate_pool",
        "weights": {
            "semantic": SEMANTIC_WEIGHT,
            "direct_skill": SKILL_WEIGHT,
            "tfidf": TFIDF_WEIGHT,
            "graph": GRAPH_WEIGHT,
        },
        "integrity_checks": {
            key: bool(value)
            for key, value in checks.items()
        },
        "limitations": [
            "AI-generated provisional relevance labels",
            "Only three candidate profiles",
            "Heuristically sampled candidate pool",
            "Limited knowledge graph coverage",
            (
                "Production search text does not explicitly "
                "include full job descriptions"
            ),
            "Not an end-to-end production API evaluation",
        ],
    }

    with open(
        OUTPUT / "experiment_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print("\n=== FOUR-MODEL COMPARISON ===")

    print(
        summary[
            ["model"] + METRIC_COLUMNS
        ].round(4).to_string(index=False)
    )

    print("\n=== KNOWLEDGE GRAPH COVERAGE ===")

    print(
        graph_df.round(4).to_string(index=False)
    )

    print("\n=== GRAPH ABLATION: D MINUS C ===")

    delta_columns = [
        "user_id"
    ] + [
        f"delta_{metric}"
        for metric in METRIC_COLUMNS
    ]

    print(
        ablation[
            delta_columns
        ].round(4).to_string(index=False)
    )

    print(
        "\nExperiment integrity checks:",
        f"{sum(checks.values())}/{len(checks)}",
    )

    print(
        "\nResults saved to:",
        OUTPUT.relative_to(ROOT),
    )

    print(
        "\nLIMITATION: Results measure ranking performance "
        "against AI-provisional relevance judgments, "
        "not independently verified real-world accuracy."
    )

    print("\nEVALUATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
