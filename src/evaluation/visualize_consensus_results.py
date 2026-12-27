
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

ROBUSTNESS = ROOT / "results/cross_ai_robustness_december"

CONSENSUS = ROOT / "results/consensus_evaluation_december"

DATA = ROOT / "data/processed/evaluation"

OUTPUT = CONSENSUS / "figures"

MODELS = [
    "A_tfidf",
    "B_semantic",
    "C_hybrid_without_graph",
    "D_adaptive_graph_hybrid",
]

MODEL_NAMES = [
    "TF-IDF",
    "Semantic",
    "Hybrid",
    "Graph Hybrid",
]

REVIEWERS = [
    "ChatGPT",
    "Second_AI",
    "Multi_AI_consensus",
]

REVIEWER_NAMES = [
    "ChatGPT",
    "Second AI",
    "AI Consensus",
]

COLORS = [
    "#2563EB",
    "#F59E0B",
    "#0D9488",
]

PROFILE_NAMES = {
    "DA001": "Data Analyst",
    "DS001": "Data Scientist",
    "ML001": "ML Engineer",
}

FOOTNOTE = (
    "AI-generated relevance judgments | "
    "3 profiles | 180 candidate-job pairs"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
})


def save_figure(fig, filename):
    fig.text(
        0.5,
        0.015,
        FOOTNOTE,
        ha="center",
        fontsize=8,
        color="#64748B",
    )

    fig.tight_layout(rect=[0, 0.045, 1, 1])

    fig.savefig(
        OUTPUT / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        OUTPUT / f"{filename}.pdf",
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"PASS | {filename}")


def comparison_chart(
    results,
    metrics,
    titles,
    filename,
    ylabel,
    upper_limit,
):
    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5.5),
    )

    x = np.arange(len(MODELS))
    width = 0.24

    for ax, metric, title in zip(
        axes, metrics, titles
    ):
        for i, reviewer in enumerate(REVIEWERS):
            values = (
                results.loc[
                    results["reviewer"] == reviewer
                ]
                .set_index("model")
                .loc[MODELS, metric]
                .to_numpy()
            )

            bars = ax.bar(
                x + (i - 1) * width,
                values,
                width,
                label=REVIEWER_NAMES[i],
                color=COLORS[i],
            )

            ax.bar_label(
                bars,
                fmt="%.3f",
                fontsize=7,
                padding=3,
            )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(
            MODEL_NAMES,
            rotation=15,
        )
        ax.set_ylim(0, upper_limit)
        ax.grid(
            axis="y",
            alpha=0.2,
        )
        ax.set_axisbelow(True)

    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(1.05, 1.20),
        ncol=3,
        frameon=False,
    )

    save_figure(fig, filename)


def agreement_matrix(agreement):
    overall = agreement.loc[
        agreement["user_id"] == "OVERALL"
    ].iloc[0]

    matrix = np.array([
        [
            overall["both_negative"],
            overall["second_ai_only_positive"],
        ],
        [
            overall["chatgpt_only_positive"],
            overall["both_positive"],
        ],
    ], dtype=int)

    assert matrix.sum() == 180

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
    )

    for i in range(2):
        for j in range(2):
            value = matrix[i, j]

            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=24,
                fontweight="bold",
                color=(
                    "white"
                    if value > matrix.max() / 2
                    else "#0F172A"
                ),
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "Not relevant",
        "Relevant",
    ])

    ax.set_yticklabels([
        "Not relevant",
        "Relevant",
    ])

    ax.set_xlabel("Second AI judgment")
    ax.set_ylabel("ChatGPT judgment")

    ax.set_title(
        "Cross-AI Reviewer Agreement\n"
        f"Agreement: "
        f"{overall['agreement_percent']:.2f}% | "
        f"Cohen's kappa: "
        f"{overall['cohens_kappa']:.4f}"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Candidate-job pairs",
        shrink=0.8,
    )

    save_figure(
        fig,
        "04_reviewer_agreement_matrix",
    )


def profile_agreement(agreement):
    profiles = agreement.loc[
        agreement["user_id"] != "OVERALL"
    ].copy()

    profiles["profile"] = (
        profiles["user_id"].map(PROFILE_NAMES)
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        profiles["profile"],
        profiles["agreement_percent"],
        color=[
            "#2563EB",
            "#F59E0B",
            "#0D9488",
        ],
        width=0.55,
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5,
    )

    overall = agreement.loc[
        agreement["user_id"] == "OVERALL",
        "agreement_percent",
    ].iloc[0]

    ax.axhline(
        overall,
        color="#475569",
        linestyle="--",
        label=f"Overall: {overall:.2f}%",
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Reviewer agreement (%)")
    ax.set_title("Agreement by Candidate Profile")

    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "05_profile_agreement",
    )


def graph_ablation_chart(ablation):
    macro = (
        ablation.loc[
            ablation["user_id"] == "MACRO_AVERAGE"
        ]
        .set_index("reviewer")
        .loc[REVIEWERS]
    )

    metrics = [
        "delta_precision_at_10",
        "delta_recall_at_10",
        "delta_ndcg_at_10",
    ]

    names = [
        "Precision@10",
        "Recall@10",
        "NDCG@10",
    ]

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    x = np.arange(len(metrics))
    width = 0.24

    for i, reviewer in enumerate(REVIEWERS):
        values = (
            macro.loc[reviewer, metrics]
            .astype(float)
            .to_numpy()
        )

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=REVIEWER_NAMES[i],
            color=COLORS[i],
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=4,
            fontsize=9,
        )

    ax.axhline(
        0,
        color="#475569",
        linewidth=1,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names)

    ax.set_ylabel("Absolute metric change (D - C)")

    ax.set_title(
        "Knowledge Graph Contribution "
        "Across Benchmarks"
    )

    ax.set_ylim(
        min(-0.005, macro[metrics].min().min() - 0.005),
        max(0.045, macro[metrics].max().max() + 0.01),
    )

    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "06_graph_ablation_across_benchmarks",
    )


def consensus_distribution(labels):
    counts = pd.crosstab(
        labels["user_id"],
        labels["career_relevant"],
    ).reindex(
        ["DA001", "DS001", "ML001"],
        fill_value=0,
    )

    assert counts.to_numpy().sum() == 180
    assert counts.sum(axis=1).eq(60).all()

    negative = counts[0].to_numpy()
    positive = counts[1].to_numpy()

    names = [
        PROFILE_NAMES[p]
        for p in counts.index
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5.5)
    )

    relevant_bars = ax.bar(
        names,
        positive,
        color="#0D9488",
        label="Relevant",
        width=0.55,
    )

    negative_bars = ax.bar(
        names,
        negative,
        bottom=positive,
        color="#94A3B8",
        label="Not relevant",
        width=0.55,
    )

    ax.bar_label(
        relevant_bars,
        label_type="center",
        color="white",
        fontweight="bold",
    )

    ax.bar_label(
        negative_bars,
        label_type="center",
        color="#0F172A",
        fontweight="bold",
    )

    ax.set_ylim(0, 70)
    ax.set_ylabel("Candidate-job pairs")

    ax.set_title(
        "Final Consensus Relevance Distribution\n"
        f"{positive.sum()} relevant | "
        f"{negative.sum()} not relevant"
    )

    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "07_consensus_relevance_distribution",
    )


def main():
    print("=" * 65)
    print("CAREERINTEL | FINAL RESEARCH VISUALIZATIONS")
    print("=" * 65)

    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT}"
        )

    cross_results = pd.read_csv(
        ROBUSTNESS / "model_comparison_by_reviewer.csv"
    )

    consensus_results = pd.read_csv(
        CONSENSUS / "model_comparison_summary.csv"
    )

    consensus_results["reviewer"] = (
        "Multi_AI_consensus"
    )

    results = pd.concat(
        [cross_results, consensus_results],
        ignore_index=True,
    )

    agreement = pd.read_csv(
        ROBUSTNESS / "reviewer_agreement.csv"
    )

    cross_ablation = pd.read_csv(
        ROBUSTNESS / "graph_ablation_by_reviewer.csv"
    )

    consensus_ablation = pd.read_csv(
        CONSENSUS / "graph_ablation_results.csv"
    )

    ablation = pd.concat(
        [cross_ablation, consensus_ablation],
        ignore_index=True,
    )

    labels = pd.read_csv(
        DATA / "december_relevance_consensus.csv"
    )

    assert len(results) == 12
    assert len(agreement) == 4
    assert len(ablation) == 12
    assert len(labels) == 180

    assert set(results["reviewer"]) == set(REVIEWERS)
    assert set(results["model"]) == set(MODELS)

    assert not results.duplicated(
        ["reviewer", "model"]
    ).any()

    assert labels["career_relevant"].isin(
        [0, 1]
    ).all()

    assert labels["review_id"].is_unique

    print("PASS | Input data validated")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_chart(
        results,
        ["precision_at_5", "precision_at_10"],
        ["Precision@5", "Precision@10"],
        "01_cross_reviewer_precision",
        "Precision",
        1.15,
    )

    comparison_chart(
        results,
        ["recall_at_5", "recall_at_10"],
        ["Recall@5", "Recall@10"],
        "02_cross_reviewer_recall",
        "Pool-level recall",
        0.55,
    )

    comparison_chart(
        results,
        ["ndcg_at_5", "ndcg_at_10"],
        ["NDCG@5", "NDCG@10"],
        "03_cross_reviewer_ndcg",
        "NDCG",
        1.15,
    )

    agreement_matrix(agreement)

    profile_agreement(agreement)

    graph_ablation_chart(ablation)

    consensus_distribution(labels)

    png_files = list(OUTPUT.glob("*.png"))
    pdf_files = list(OUTPUT.glob("*.pdf"))

    checks = {
        "Seven PNG figures": len(png_files) == 7,
        "Seven PDF figures": len(pdf_files) == 7,
        "All files non-empty": all(
            p.stat().st_size > 0
            for p in png_files + pdf_files
        ),
        "Matching PNG and PDF names": (
            {p.stem for p in png_files}
            == {p.stem for p in pdf_files}
        ),
    }

    print("\n=== FIGURE VALIDATION ===")

    for name, passed in checks.items():
        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    assert all(checks.values())

    print("\nValidation: 4/4")
    print(f"Figures generated: {len(png_files)}")
    print(f"Total output files: {len(png_files + pdf_files)}")
    print(f"Output directory: {OUTPUT}")

    print("\nFINAL VISUALIZATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
