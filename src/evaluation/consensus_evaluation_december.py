
"""
CareerIntel: Multi-AI consensus evaluation.

Reconstructs the December consensus relevance benchmark
using two complete AI reviews and a third AI adjudication
of disputed cases.

Reuses frozen model rankings without retraining or
modifying the original experimental results.

Run from the project root:

python -m src.evaluation.consensus_evaluation_december
"""

from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

from src.evaluation.cross_ai_robustness_evaluation import (
    validate_review,
    evaluate_rankings,
    calculate_ablation,
    load_csv,
    REVIEW_FIELDS,
    KEYS,
    METRICS,
    MODELS,
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed" / "evaluation"

ORIGINAL_RESULTS = (
    ROOT / "results" / "four_model_comparison_december"
)

CONSENSUS_RESULTS = (
    ROOT / "results" / "consensus_evaluation_december"
)

OUTPUT = (
    ROOT / "results"
    / "consensus_evaluation_december_reproduced"
)

BLIND_PATH = (
    DATA / "december_blind_relevance_review.csv"
)

FIRST_PATH = (
    DATA / "december_relevance_review_ai_provisional.csv"
)

SECOND_PATH = (
    DATA / "december_relevance_review_ai2_validated.csv"
)

THIRD_BLIND_PATH = (
    DATA / "december_blind_adjudication_19.csv"
)

THIRD_PATH = (
    DATA / "december_adjudication_third_ai.csv"
)

EXISTING_CONSENSUS_PATH = (
    DATA / "december_relevance_consensus.csv"
)

RANKINGS_PATH = (
    ORIGINAL_RESULTS / "ranked_candidates.csv"
)

IDENTITY_KEYS = ["review_id"] + KEYS

REVIEWER = "Multi_AI_consensus"


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def identity_set(frame):

    return set(
        frame[IDENTITY_KEYS].itertuples(
            index=False,
            name=None,
        )
    )


def validate_blind(blind):

    assert len(blind) == 180

    assert blind["review_id"].is_unique

    assert not blind.duplicated(KEYS).any()

    assert blind["user_id"].nunique() == 3

    assert blind.groupby("user_id").size().eq(60).all()

    for column in REVIEW_FIELDS:

        assert column in blind.columns

        assert blind[column].eq("").all(), (
            f"Blind benchmark contains review data: {column}"
        )

    print("PASS | Original blind benchmark validated")


def validate_third_review(
    third,
    third_blind,
    disputed,
    blind,
):

    assert len(third) == 19

    assert len(third_blind) == 19

    assert third["review_id"].is_unique

    assert third_blind["review_id"].is_unique

    assert not third.duplicated(KEYS).any()

    assert not third_blind.duplicated(KEYS).any()

    assert identity_set(third) == identity_set(disputed)

    assert identity_set(third_blind) == identity_set(
        disputed
    )

    assert set(third_blind.columns) == set(blind.columns)

    assert set(blind.columns).issubset(third.columns)

    allowed_extra = {
        "label_source",
        "human_verified",
    }

    assert not (
        set(third.columns)
        - set(blind.columns)
        - allowed_extra
    )

    if "human_verified" in third.columns:

        assert (
            third["human_verified"]
            .str.strip()
            .str.lower()
            .eq("false")
            .all()
        )

    for column in REVIEW_FIELDS:

        assert third_blind[column].eq("").all()

    original_columns = [
        column
        for column in blind.columns
        if column not in REVIEW_FIELDS
    ]

    expected = (
        blind.loc[
            blind["review_id"].isin(
                disputed["review_id"]
            ),
            original_columns,
        ]
        .sort_values("review_id")
        .reset_index(drop=True)
    )

    for name, frame in [
        ("Third blind benchmark", third_blind),
        ("Third AI review", third),
    ]:

        actual = (
            frame[original_columns]
            .sort_values("review_id")
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(
            expected,
            actual,
        )

        print(f"PASS | {name}: identity preserved")

    assert third["career_relevant"].isin(
        ["0", "1"]
    ).all()

    assert third["review_confidence"].isin(
        ["high", "medium", "low"]
    ).all()

    assert third["reviewer_id"].str.strip().ne("").all()

    assert third["review_notes"].str.strip().ne("").all()

    third = third.copy()

    third["career_relevant"] = (
        third["career_relevant"].astype(int)
    )

    print("PASS | All 19 third-AI judgments validated")

    return third


def construct_consensus(
    blind,
    first,
    second,
    third,
):

    first_labels = first[
        IDENTITY_KEYS + ["career_relevant"]
    ].rename(
        columns={
            "career_relevant": "chatgpt_label",
        }
    )

    second_labels = second[
        IDENTITY_KEYS + ["career_relevant"]
    ].rename(
        columns={
            "career_relevant": "second_ai_label",
        }
    )

    third_labels = third[
        IDENTITY_KEYS + ["career_relevant"]
    ].rename(
        columns={
            "career_relevant": "third_ai_label",
        }
    )

    consensus = blind.merge(
        first_labels,
        on=IDENTITY_KEYS,
        how="left",
        validate="one_to_one",
    )

    consensus = consensus.merge(
        second_labels,
        on=IDENTITY_KEYS,
        how="left",
        validate="one_to_one",
    )

    consensus = consensus.merge(
        third_labels,
        on=IDENTITY_KEYS,
        how="left",
        validate="one_to_one",
    )

    assert len(consensus) == 180

    assert consensus["chatgpt_label"].notna().all()

    assert consensus["second_ai_label"].notna().all()

    agreed = (
        consensus["chatgpt_label"]
        == consensus["second_ai_label"]
    )

    disputed = ~agreed

    assert int(agreed.sum()) == 161

    assert int(disputed.sum()) == 19

    assert consensus.loc[
        agreed, "third_ai_label"
    ].isna().all()

    assert consensus.loc[
        disputed, "third_ai_label"
    ].notna().all()

    consensus["career_relevant"] = (
        consensus["chatgpt_label"].astype(int)
    )

    votes = (
        consensus.loc[disputed, "chatgpt_label"]
        + consensus.loc[disputed, "second_ai_label"]
        + consensus.loc[disputed, "third_ai_label"]
    )

    consensus.loc[
        disputed,
        "career_relevant",
    ] = (votes >= 2).astype(int)

    consensus["career_relevant"] = (
        consensus["career_relevant"].astype(int)
    )

    consensus["label_source"] = np.where(
        agreed,
        "two_AI_agreement",
        "third_AI_majority_vote",
    )

    consensus["reviewer_id"] = REVIEWER

    consensus["human_verified"] = False

    consensus["review_notes"] = np.where(
        agreed,
        "Both initial AI reviewers agreed.",
        "Disagreement resolved by third AI majority vote.",
    )

    consensus["third_ai_label"] = (
        consensus["third_ai_label"].astype("Int64")
    )

    assert consensus["review_id"].is_unique

    assert not consensus.duplicated(KEYS).any()

    assert consensus["career_relevant"].isin(
        [0, 1]
    ).all()

    assert int(consensus["career_relevant"].sum()) == 71

    print("PASS | 161 agreed judgments retained")

    print("PASS | 19 disputed judgments adjudicated")

    print("PASS | 180 binary consensus labels generated")

    return consensus


def compare_existing_consensus(consensus):

    existing = load_csv(EXISTING_CONSENSUS_PATH)

    assert len(existing) == 180

    assert existing["review_id"].is_unique

    assert not existing.duplicated(KEYS).any()

    columns = (
        IDENTITY_KEYS
        + ["career_relevant"]
    )

    expected = (
        existing[columns]
        .sort_values("review_id")
        .reset_index(drop=True)
        .astype(str)
    )

    actual = (
        consensus[columns]
        .sort_values("review_id")
        .reset_index(drop=True)
        .astype(str)
    )

    pd.testing.assert_frame_equal(
        expected,
        actual,
    )

    print(
        "PASS | All 180 existing consensus labels "
        "reproduced exactly"
    )


def validate_rankings(ranked, blind):

    assert len(ranked) == 720

    assert set(ranked["model"]) == set(MODELS)

    assert not ranked.duplicated(
        ["model"] + KEYS
    ).any()

    expected_pairs = set(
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

        assert actual_pairs == expected_pairs, (
            f"Candidate mismatch: {model}"
        )

        assert len(group) == 180

    print("PASS | All 720 frozen rankings validated")


def compare_metric_table(
    actual,
    filename,
    keys,
    columns,
):

    expected = pd.read_csv(
        CONSENSUS_RESULTS / filename
    )

    assert len(expected) == len(actual)

    assert not expected.duplicated(keys).any()

    assert not actual.duplicated(keys).any()

    expected = (
        expected.set_index(keys)
        .sort_index()
    )

    actual = (
        actual.set_index(keys)
        .sort_index()
    )

    pd.testing.assert_index_equal(
        expected.index,
        actual.index,
    )

    np.testing.assert_allclose(
        expected[columns].to_numpy(dtype=float),
        actual[columns].to_numpy(dtype=float),
        atol=5e-5,
        rtol=0,
    )

    print(f"PASS | Existing {filename} reproduced")


def main():

    print("=" * 70)

    print("CAREERINTEL | MULTI-AI CONSENSUS EVALUATION")

    print("=" * 70)

    if OUTPUT.exists() and any(OUTPUT.iterdir()):

        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT}"
        )

    required_paths = [
        BLIND_PATH,
        FIRST_PATH,
        SECOND_PATH,
        THIRD_BLIND_PATH,
        THIRD_PATH,
        EXISTING_CONSENSUS_PATH,
        RANKINGS_PATH,
        CONSENSUS_RESULTS / "metrics_by_profile.csv",
        CONSENSUS_RESULTS / "model_comparison_summary.csv",
        CONSENSUS_RESULTS / "graph_ablation_results.csv",
    ]

    for path in required_paths:

        if not path.is_file():

            raise FileNotFoundError(path)

    original_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in required_paths
    }

    print("\n=== BENCHMARK VALIDATION ===")

    blind = load_csv(BLIND_PATH)

    validate_blind(blind)

    first = validate_review(
        load_csv(FIRST_PATH),
        blind,
        "ChatGPT",
    )

    second = validate_review(
        load_csv(SECOND_PATH),
        blind,
        "Second AI",
    )

    paired = first.merge(
        second,
        on=IDENTITY_KEYS,
        suffixes=("_chatgpt", "_second_ai"),
        validate="one_to_one",
    )

    assert len(paired) == 180

    disputed = paired.loc[
        paired["career_relevant_chatgpt"]
        != paired["career_relevant_second_ai"]
    ].copy()

    assert len(disputed) == 19

    print("PASS | Exactly 19 disagreements identified")

    third = validate_third_review(
        load_csv(THIRD_PATH),
        load_csv(THIRD_BLIND_PATH),
        disputed,
        blind,
    )

    print("\n=== CONSENSUS CONSTRUCTION ===")

    consensus = construct_consensus(
        blind,
        first,
        second,
        third,
    )

    compare_existing_consensus(consensus)

    distribution = (
        consensus.groupby("user_id")
        ["career_relevant"]
        .agg(["count", "sum"])
        .rename(
            columns={
                "count": "candidate_pairs",
                "sum": "relevant",
            }
        )
        .reset_index()
    )

    distribution["non_relevant"] = (
        distribution["candidate_pairs"]
        - distribution["relevant"]
    )

    expected_counts = {
        "DA001": 21,
        "DS001": 23,
        "ML001": 27,
    }

    actual_counts = dict(
        zip(
            distribution["user_id"],
            distribution["relevant"],
        )
    )

    assert actual_counts == expected_counts

    print("\n=== CONSENSUS LABEL DISTRIBUTION ===")

    print(distribution.to_string(index=False))

    print("\n=== FROZEN RANKING EVALUATION ===")

    ranked = pd.read_csv(
        RANKINGS_PATH,
        dtype={
            "user_id": str,
            "job_id": str,
        },
    )

    validate_rankings(ranked, blind)

    metrics = evaluate_rankings(
        ranked,
        consensus,
        REVIEWER,
    )

    summary = (
        metrics.groupby(
            ["reviewer", "model"],
            as_index=False,
        )[METRICS].mean()
    )

    ablation = calculate_ablation(metrics)

    delta_columns = [
        f"delta_{metric}"
        for metric in METRICS
    ]

    checks = {
        "180 unique consensus pairs": (
            len(consensus) == 180
            and not consensus.duplicated(KEYS).any()
        ),
        "161 agreed cases": (
            consensus["label_source"]
            .eq("two_AI_agreement")
            .sum() == 161
        ),
        "19 majority-vote cases": (
            consensus["label_source"]
            .eq("third_AI_majority_vote")
            .sum() == 19
        ),
        "71 relevant cases": (
            consensus["career_relevant"].sum() == 71
        ),
        "109 non-relevant cases": (
            consensus["career_relevant"].eq(0).sum()
            == 109
        ),
        "12 profile-model metric records": (
            len(metrics) == 12
        ),
        "Four model summaries": (
            len(summary) == 4
        ),
        "Four graph ablation records": (
            len(ablation) == 4
        ),
        "All ranking metrics finite": (
            np.isfinite(
                metrics[METRICS].to_numpy()
            ).all()
        ),
        "All ranking metrics within zero and one": (
            metrics[METRICS].ge(0).all().all()
            and metrics[METRICS].le(1).all().all()
        ),
        "All graph ablation values finite": (
            np.isfinite(
                ablation[delta_columns].to_numpy()
            ).all()
        ),
        "Original consensus graph ablation reproduced": (
            np.allclose(
                ablation[delta_columns].to_numpy(),
                0,
                atol=1e-12,
                rtol=0,
            )
        ),
    }

    print("\n=== CONSENSUS VALIDATION ===")

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    assert all(checks.values())

    print("\n=== REPRODUCIBILITY CHECKS ===")

    compare_metric_table(
        metrics,
        "metrics_by_profile.csv",
        ["model", "user_id"],
        METRICS,
    )

    compare_metric_table(
        summary,
        "model_comparison_summary.csv",
        ["model"],
        METRICS,
    )

    compare_metric_table(
        ablation,
        "graph_ablation_results.csv",
        ["user_id"],
        delta_columns,
    )

    current_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in required_paths
    }

    assert original_hashes == current_hashes

    print("PASS | Original input files remain unchanged")

    metadata = {
        "benchmark": "Multi-AI consensus",
        "candidate_pairs": 180,
        "profiles": 3,
        "models": MODELS,
        "agreed_cases": 161,
        "third_ai_adjudicated_cases": 19,
        "third_ai_reviewer": sorted(
            third["reviewer_id"].unique().tolist()
        ),
        "relevant_cases": 71,
        "non_relevant_cases": 109,
        "human_verified": False,
        "ranking_policy": "Original frozen rankings",
        "aggregation": "Macro-average across profiles",
        "reproduction": {
            "consensus_labels_reproduced": 180,
            "metric_tables_reproduced": 3,
            "metric_comparison_atol": 5e-5,
            "validation_checks_passed": int(
                sum(checks.values())
            ),
            "validation_checks_total": len(checks),
            "original_inputs_unchanged": True,
        },
        "input_sha256": original_hashes,
        "limitations": [
            "AI-generated relevance judgments",
            "AI reviewer identities are self-reported",
            "Third reviewer assessed disagreements only",
            "Third reviewer used more explicit relevance criteria",
            "Only three candidate profiles",
            "Recall restricted to evaluation candidate pool",
            "No statistical significance claim",
        ],
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "december_relevance_consensus.csv": consensus,
        "consensus_relevance_distribution.csv": distribution,
        "metrics_by_profile.csv": metrics,
        "model_comparison_summary.csv": summary,
        "graph_ablation_results.csv": ablation,
    }

    for filename, dataframe in outputs.items():

        dataframe.to_csv(
            OUTPUT / filename,
            index=False,
        )

    with (
        OUTPUT / "experiment_metadata.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    print("\n=== FINAL MODEL COMPARISON ===")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n=== FINAL GRAPH ABLATION ===")

    print(
        ablation.round(4).to_string(index=False)
    )

    print(
        "\nValidation:",
        f"{sum(checks.values())}/{len(checks)}",
    )

    print("Consensus labels reproduced: 180/180")

    print("Metric tables reproduced: 3/3")

    print("Original results preserved: YES")

    print("Results saved to:", OUTPUT.relative_to(ROOT))

    print(
        "\nMULTI-AI CONSENSUS REPRODUCTION "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
