
"""Evaluate frozen CareerIntel rankings against two AI reviewers."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.careerintel.eval.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    mrr,
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed" / "evaluation"

ORIGINAL_RESULTS = (
    ROOT / "results" / "four_model_comparison_december"
)

OUTPUT = (
    ROOT / "results" / "cross_ai_robustness_december"
)

KEYS = ["user_id", "job_id"]

REVIEW_FIELDS = {
    "career_relevant",
    "experience_suitable",
    "review_confidence",
    "review_notes",
    "reviewer_id",
    "reviewed_at",
}

MODELS = [
    "A_tfidf",
    "B_semantic",
    "C_hybrid_without_graph",
    "D_adaptive_graph_hybrid",
]

METRICS = [
    "precision_at_5",
    "precision_at_10",
    "recall_at_5",
    "recall_at_10",
    "ndcg_at_5",
    "ndcg_at_10",
    "mrr",
]


def load_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
    )


def validate_review(review, blind, name):

    assert len(review) == 180
    assert review["review_id"].is_unique
    assert not review.duplicated(KEYS).any()

    required_columns = set(blind.columns)

    allowed_extra_columns = {
        "label_source",
        "human_verified",
    }

    missing_columns = (
        required_columns - set(review.columns)
    )

    unexpected_columns = (
        set(review.columns)
        - required_columns
        - allowed_extra_columns
    )

    assert not missing_columns, (
        f"{name}: Missing columns: {missing_columns}"
    )

    assert not unexpected_columns, (
        f"{name}: Unexpected columns: {unexpected_columns}"
    )

    if "human_verified" in review.columns:
        assert review["human_verified"].str.strip().str.lower().eq(
            "false"
        ).all(), f"{name}: Unexpected human verification status"

    print(f"PASS | {name}: Column schema validated")

    assert review["career_relevant"].isin(
        ["0", "1"]
    ).all()

    assert review["review_confidence"].isin(
        ["high", "medium", "low"]
    ).all()

    assert review["reviewer_id"].str.strip().ne("").all()
    assert review["review_notes"].str.strip().ne("").all()

    original_columns = [
        column
        for column in blind.columns
        if column not in REVIEW_FIELDS
    ]

    expected = (
        blind[original_columns]
        .sort_values("review_id")
        .reset_index(drop=True)
    )

    actual = (
        review[original_columns]
        .sort_values("review_id")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        expected,
        actual,
    )

    print(f"PASS | {name}: benchmark identity preserved")

    review = review.copy()

    review["career_relevant"] = (
        review["career_relevant"].astype(int)
    )

    return review


def calculate_agreement(first, second):

    a = np.asarray(first, dtype=int)
    b = np.asarray(second, dtype=int)

    n = len(a)

    agreement = float(np.mean(a == b))

    expected = float(
        np.mean(a == 1) * np.mean(b == 1)
        + np.mean(a == 0) * np.mean(b == 0)
    )

    kappa = (
        (agreement - expected) / (1 - expected)
        if expected < 1
        else np.nan
    )

    return {
        "pairs": n,
        "agreed": int((a == b).sum()),
        "disagreed": int((a != b).sum()),
        "agreement_percent": agreement * 100,
        "cohens_kappa": kappa,
        "chatgpt_relevant": int(a.sum()),
        "second_ai_relevant": int(b.sum()),
        "both_negative": int(
            ((a == 0) & (b == 0)).sum()
        ),
        "both_positive": int(
            ((a == 1) & (b == 1)).sum()
        ),
        "chatgpt_only_positive": int(
            ((a == 1) & (b == 0)).sum()
        ),
        "second_ai_only_positive": int(
            ((a == 0) & (b == 1)).sum()
        ),
    }


def evaluate_rankings(ranked, review, reviewer):

    labels = review[
        KEYS + ["career_relevant"]
    ].rename(
        columns={
            "career_relevant": "evaluation_relevance"
        }
    )

    merged = ranked.merge(
        labels,
        on=KEYS,
        how="left",
        validate="many_to_one",
    )

    assert len(merged) == 720

    assert merged[
        "evaluation_relevance"
    ].notna().all()

    records = []

    for (model, user_id), group in merged.groupby(
        ["model", "user_id"]
    ):

        group = group.sort_values("rank")

        assert len(group) == 60
        assert group["job_id"].is_unique

        assert group["rank"].tolist() == list(
            range(1, 61)
        )

        ranked_ids = group["job_id"].tolist()

        relevant = set(
            group.loc[
                group["evaluation_relevance"] == 1,
                "job_id",
            ]
        )

        gains = dict(
            zip(
                group["job_id"],
                group["evaluation_relevance"],
            )
        )

        records.append({
            "reviewer": reviewer,
            "model": model,
            "user_id": user_id,
            "candidate_count": len(group),
            "relevant_count": len(relevant),

            "precision_at_5": precision_at_k(
                ranked_ids, relevant, 5
            ),

            "precision_at_10": precision_at_k(
                ranked_ids, relevant, 10
            ),

            "recall_at_5": recall_at_k(
                ranked_ids, relevant, 5
            ),

            "recall_at_10": recall_at_k(
                ranked_ids, relevant, 10
            ),

            "ndcg_at_5": ndcg_at_k(
                ranked_ids, gains, 5
            ),

            "ndcg_at_10": ndcg_at_k(
                ranked_ids, gains, 10
            ),

            "mrr": mrr(
                ranked_ids, relevant
            ),
        })

    return pd.DataFrame(records)


def calculate_ablation(metrics):

    records = []

    for reviewer, group in metrics.groupby("reviewer"):

        c = group.loc[
            group["model"] == MODELS[2]
        ].set_index("user_id")

        d = group.loc[
            group["model"] == MODELS[3]
        ].set_index("user_id")

        assert set(c.index) == set(d.index)

        delta = d[METRICS] - c[METRICS]

        for user_id, row in delta.iterrows():

            records.append({
                "reviewer": reviewer,
                "user_id": user_id,
                **{
                    f"delta_{metric}": float(row[metric])
                    for metric in METRICS
                },
            })

        records.append({
            "reviewer": reviewer,
            "user_id": "MACRO_AVERAGE",
            **{
                f"delta_{metric}": float(
                    delta[metric].mean()
                )
                for metric in METRICS
            },
        })

    return pd.DataFrame(records)


def main():

    print("=" * 70)
    print("CAREERINTEL | CROSS-AI ROBUSTNESS EVALUATION")
    print("=" * 70)

    if OUTPUT.exists() and any(OUTPUT.iterdir()):

        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT}"
        )

    blind = load_csv(
        DATA / "december_blind_relevance_review.csv"
    )

    assert len(blind) == 180
    assert blind["review_id"].is_unique
    assert not blind.duplicated(KEYS).any()

    assert blind["career_relevant"].eq("").all()

    assert blind.groupby("user_id").size().eq(60).all()
    assert blind["user_id"].nunique() == 3

    first = validate_review(
        load_csv(
            DATA
            / "december_relevance_review_ai_provisional.csv"
        ),
        blind,
        "ChatGPT",
    )

    second = validate_review(
        load_csv(
            DATA
            / "december_relevance_review_ai2_validated.csv"
        ),
        blind,
        "Second AI",
    )

    paired = first.merge(
        second,
        on=["review_id"] + KEYS,
        suffixes=("_chatgpt", "_second_ai"),
        validate="one_to_one",
    )

    assert len(paired) == 180

    agreement_records = []

    for user_id, group in paired.groupby("user_id"):

        agreement_records.append({
            "user_id": user_id,
            **calculate_agreement(
                group["career_relevant_chatgpt"],
                group["career_relevant_second_ai"],
            ),
        })

    agreement_records.append({
        "user_id": "OVERALL",
        **calculate_agreement(
            paired["career_relevant_chatgpt"],
            paired["career_relevant_second_ai"],
        ),
    })

    agreement = pd.DataFrame(agreement_records)

    print("\n=== REVIEWER AGREEMENT ===")

    print(
        agreement.round(4).to_string(index=False)
    )

    ranked = pd.read_csv(
        ORIGINAL_RESULTS / "ranked_candidates.csv"
    )

    assert len(ranked) == 720

    assert set(ranked["model"]) == set(MODELS)

    assert not ranked.duplicated(
        ["model"] + KEYS
    ).any()

    benchmark_pairs = set(
        blind[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    for model, group in ranked.groupby("model"):

        actual_pairs = set(
            group[KEYS].itertuples(
                index=False,
                name=None,
            )
        )

        assert actual_pairs == benchmark_pairs

    first_metrics = evaluate_rankings(
        ranked,
        first,
        "ChatGPT",
    )

    second_metrics = evaluate_rankings(
        ranked,
        second,
        "Second_AI",
    )

    metrics = pd.concat(
        [first_metrics, second_metrics],
        ignore_index=True,
    )

    summary = (
        metrics.groupby(
            ["reviewer", "model"],
            as_index=False,
        )[METRICS].mean()
    )

    original = pd.read_csv(
        ORIGINAL_RESULTS
        / "model_comparison_summary.csv"
    ).set_index("model").loc[MODELS, METRICS]

    reproduced = (
        summary.loc[
            summary["reviewer"] == "ChatGPT"
        ]
        .set_index("model")
        .loc[MODELS, METRICS]
    )

    np.testing.assert_allclose(
        original.to_numpy(),
        reproduced.to_numpy(),
        atol=5e-5,
        rtol=0,
    )

    print("\nPASS | Original ChatGPT metrics reproduced")

    ablation = calculate_ablation(metrics)

    sensitivity = (
        summary.loc[
            summary["reviewer"] == "Second_AI"
        ].set_index("model")[METRICS]
        -
        summary.loc[
            summary["reviewer"] == "ChatGPT"
        ].set_index("model")[METRICS]
    ).reset_index()

    disagreements = paired.loc[
        paired["career_relevant_chatgpt"]
        != paired["career_relevant_second_ai"]
    ].copy()

    checks = {
        "180 paired reviewer judgments": (
            len(paired) == 180
        ),
        "24 profile-model-reviewer metric records": (
            len(metrics) == 24
        ),
        "Eight model summaries": (
            len(summary) == 8
        ),
        "Eight graph ablation records": (
            len(ablation) == 8
        ),
        "Four reviewer sensitivity records": (
            len(sensitivity) == 4
        ),
        "All metrics finite": (
            np.isfinite(
                metrics[METRICS].to_numpy()
            ).all()
        ),
        "All metrics within zero and one": (
            metrics[METRICS].ge(0).all().all()
            and metrics[METRICS].le(1).all().all()
        ),
        "Disagreement count consistent": (
            len(disagreements)
            == int(
                agreement.loc[
                    agreement["user_id"] == "OVERALL",
                    "disagreed",
                ].iloc[0]
            )
        ),
    }

    print("\n=== ROBUSTNESS VALIDATION ===")

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    assert all(checks.values())

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "reviewer_agreement.csv": agreement,
        "metrics_by_reviewer_and_profile.csv": metrics,
        "model_comparison_by_reviewer.csv": summary,
        "graph_ablation_by_reviewer.csv": ablation,
        "reviewer_sensitivity.csv": sensitivity,
        "disagreement_cases.csv": disagreements,
    }

    for filename, dataframe in outputs.items():

        dataframe.to_csv(
            OUTPUT / filename,
            index=False,
        )

    metadata = {
        "experiment": "Cross-AI robustness evaluation",
        "candidate_pairs": 180,
        "profiles": 3,
        "models": MODELS,
        "reviewers": {
            "ChatGPT": sorted(
                first["reviewer_id"].unique().tolist()
            ),
            "Second_AI": sorted(
                second["reviewer_id"].unique().tolist()
            ),
        },
        "ranking_policy": (
            "Frozen December rankings reused unchanged"
        ),
        "aggregation": "Macro-average across profiles",
        "human_verified": False,
        "limitations": [
            "Both relevance assessments are AI-generated",
            "Reviewer agreement is not ground-truth accuracy",
            "Second AI identity is self-reported",
            "Only three candidate profiles",
            "Recall is restricted to the candidate pool",
            "No statistical significance claim",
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

    print("\n=== FOUR-MODEL COMPARISON BY REVIEWER ===")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n=== GRAPH ABLATION BY REVIEWER ===")

    print(
        ablation.round(4).to_string(index=False)
    )

    print("\n=== REVIEWER SENSITIVITY ===")
    print("Second AI minus ChatGPT")

    print(
        sensitivity.round(4).to_string(index=False)
    )

    print(
        "\nValidation:",
        f"{sum(checks.values())}/{len(checks)}",
    )

    print("Results saved to:", OUTPUT.relative_to(ROOT))

    print(
        "\nCROSS-AI ROBUSTNESS EVALUATION "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
