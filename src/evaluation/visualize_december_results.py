
"""Generate CareerIntel December evaluation figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RESULTS = (
    ROOT
    / "results"
    / "four_model_comparison_december"
)

OUTPUT = RESULTS / "figures"

MODEL_ORDER = [
    "A_tfidf",
    "B_semantic",
    "C_hybrid_without_graph",
    "D_adaptive_graph_hybrid",
]

MODEL_LABELS = [
    "TF-IDF",
    "Semantic",
    "Hybrid",
    "Adaptive\nGraph Hybrid",
]

COLORS = [
    "#64748b",
    "#2563eb",
    "#7c3aed",
    "#059669",
]

PROFILE_NAMES = {
    "DA001": "Data Analyst",
    "DS001": "Data Scientist",
    "ML001": "ML Engineer",
}

FOOTNOTE = (
    "AI-provisional benchmark | "
    "3 profiles | 180 profile-job pairs"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
})


def save_figure(fig, filename):
    """Save each figure in PNG and PDF formats."""

    fig.text(
        0.5,
        0.015,
        FOOTNOTE,
        ha="center",
        fontsize=8,
        color="#64748b",
    )

    fig.tight_layout(
        rect=[0, 0.055, 1, 0.98]
    )

    for extension in ["png", "pdf"]:

        path = OUTPUT / (
            f"{filename}.{extension}"
        )

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        print(f"Saved: {path.name}")

    plt.close(fig)


def grouped_metric_chart(
    summary,
    metric,
    title,
    ylabel,
    filename,
):
    """Compare ranking metrics at K=5 and K=10."""

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    x = np.arange(len(MODEL_ORDER))
    width = 0.34

    values_5 = (
        summary[f"{metric}_at_5"]
        .to_numpy() * 100
    )

    values_10 = (
        summary[f"{metric}_at_10"]
        .to_numpy() * 100
    )

    bars_5 = ax.bar(
        x - width / 2,
        values_5,
        width,
        label="K = 5",
        color="#2563eb",
    )

    bars_10 = ax.bar(
        x + width / 2,
        values_10,
        width,
        label="K = 10",
        color="#059669",
    )

    ax.bar_label(
        bars_5,
        fmt="%.2f%%",
        padding=4,
        fontsize=10,
    )

    ax.bar_label(
        bars_10,
        fmt="%.2f%%",
        padding=4,
        fontsize=10,
    )

    ax.set_title(title, pad=18)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, MODEL_LABELS)
    ax.set_ylim(0, 115)
    ax.set_yticks(np.arange(0, 101, 20))

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=False,
    )

    save_figure(fig, filename)


def plot_mrr(summary):
    """Compare mean reciprocal rank."""

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    bars = ax.bar(
        MODEL_LABELS,
        summary["mrr"],
        color=COLORS,
        width=0.58,
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5,
    )

    ax.set_title(
        "Mean Reciprocal Rank Comparison",
        pad=18,
    )

    ax.set_ylabel("MRR")
    ax.set_ylim(0, 1.15)

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "04_mrr_comparison",
    )


def plot_graph_ablation(ablation):
    """Show graph-induced changes in ranking metrics."""

    macro = ablation.loc[
        ablation["user_id"] == "MACRO_AVERAGE"
    ].iloc[0]

    metrics = [
        "Precision@5",
        "Precision@10",
        "Recall@5",
        "Recall@10",
        "NDCG@5",
        "NDCG@10",
        "MRR",
    ]

    columns = [
        "delta_precision_at_5",
        "delta_precision_at_10",
        "delta_recall_at_5",
        "delta_recall_at_10",
        "delta_ndcg_at_5",
        "delta_ndcg_at_10",
        "delta_mrr",
    ]

    values = (
        macro[columns]
        .to_numpy(dtype=float) * 100
    )

    colors = [
        "#059669" if value > 1e-8
        else "#dc2626" if value < -1e-8
        else "#94a3b8"
        for value in values
    ]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.barh(
        metrics,
        values,
        color=colors,
        height=0.55,
    )

    labels = [
        f"{value:+.2f}"
        if abs(value) > 1e-8
        else "0.00"
        for value in values
    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=6,
    )

    ax.axvline(
        0,
        color="#334155",
        linewidth=1,
    )

    ax.set_xlim(
        min(-0.5, values.min() - 1),
        max(1, values.max() + 1),
    )

    ax.set_title(
        "Knowledge Graph Ablation: Model D − Model C",
        pad=18,
    )

    ax.set_xlabel(
        "Metric change (percentage points)"
    )

    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "05_graph_ablation",
    )


def plot_graph_coverage(coverage):
    """Compare graph availability across profiles."""

    labels = (
        coverage["user_id"]
        .map(PROFILE_NAMES)
        .tolist()
    )

    available = coverage[
        "graph_available_count"
    ].to_numpy()

    unavailable = coverage[
        "graph_unavailable_count"
    ].to_numpy()

    totals = available + unavailable

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    x = np.arange(len(labels))

    ax.bar(
        x,
        available,
        color="#059669",
        label="Graph available",
        width=0.55,
    )

    ax.bar(
        x,
        unavailable,
        bottom=available,
        color="#cbd5e1",
        label="Adaptive fallback",
        width=0.55,
    )

    for index, count in enumerate(available):

        percentage = (
            count / totals[index] * 100
        )

        ax.text(
            index,
            count / 2,
            str(count),
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )

        ax.text(
            index,
            count + unavailable[index] / 2,
            str(unavailable[index]),
            ha="center",
            va="center",
            color="#334155",
        )

        ax.text(
            index,
            totals[index] + 2,
            f"{percentage:.2f}% coverage",
            ha="center",
            fontsize=10,
        )

    overall = (
        available.sum() / totals.sum() * 100
    )

    ax.set_title(
        "Knowledge Graph Coverage by Profile\n"
        f"Overall coverage: {overall:.2f}%",
        pad=18,
    )

    ax.set_ylabel("Evaluation pairs")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, totals.max() * 1.35)

    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=False,
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        "06_graph_coverage",
    )


def plot_rank_movement(ranked):
    """Measure rank changes between Models C and D."""

    model_c = ranked.loc[
        ranked["model"]
        == "C_hybrid_without_graph"
    ]

    model_d = ranked.loc[
        ranked["model"]
        == "D_adaptive_graph_hybrid"
    ]

    comparison = model_c.merge(
        model_d,
        on=["user_id", "job_id"],
        suffixes=("_C", "_D"),
        validate="one_to_one",
    )

    assert len(comparison) == 180

    movement = (
        comparison["rank_C"]
        - comparison["rank_D"]
    )

    counts = [
        int((movement > 0).sum()),
        int((movement < 0).sum()),
        int((movement == 0).sum()),
    ]

    labels = [
        "Improved rank",
        "Declined rank",
        "Unchanged rank",
    ]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.pie(
        counts,
        labels=labels,
        colors=[
            "#059669",
            "#dc2626",
            "#94a3b8",
        ],
        startangle=90,
        counterclock=False,
        autopct=lambda pct: (
            f"{pct:.1f}%\n"
            f"({round(pct * sum(counts) / 100)})"
        ),
        pctdistance=0.78,
        wedgeprops={
            "width": 0.38,
            "edgecolor": "white",
            "linewidth": 2,
        },
    )

    ax.text(
        0,
        0.05,
        str(sum(counts)),
        ha="center",
        va="center",
        fontsize=26,
        fontweight="bold",
    )

    ax.text(
        0,
        -0.13,
        "Evaluation pairs",
        ha="center",
        fontsize=10,
        color="#64748b",
    )

    ax.set_title(
        "Rank Movement After Graph Integration",
        pad=18,
    )

    save_figure(
        fig,
        "07_rank_movement",
    )

    print("\nRank movement verification:")
    print("Improved:", counts[0])
    print("Declined:", counts[1])
    print("Unchanged:", counts[2])


def main():

    print("=" * 65)
    print("CAREERINTEL | SCIENTIFIC VISUALIZATION")
    print("=" * 65)

    required_files = [
        "model_comparison_summary.csv",
        "graph_ablation_results.csv",
        "graph_coverage_by_profile.csv",
        "ranked_candidates.csv",
    ]

    for filename in required_files:

        path = RESULTS / filename

        if not path.exists():
            raise FileNotFoundError(path)

    if OUTPUT.exists() and any(OUTPUT.iterdir()):

        raise FileExistsError(
            f"Figure directory is not empty: {OUTPUT}"
        )

    summary = pd.read_csv(
        RESULTS / "model_comparison_summary.csv"
    )

    ablation = pd.read_csv(
        RESULTS / "graph_ablation_results.csv"
    )

    coverage = pd.read_csv(
        RESULTS / "graph_coverage_by_profile.csv"
    )

    ranked = pd.read_csv(
        RESULTS / "ranked_candidates.csv"
    )

    assert len(summary) == 4
    assert len(ranked) == 720
    assert len(coverage) == 3
    assert len(ablation) == 4

    assert set(summary["model"]) == set(MODEL_ORDER)

    assert summary["label_type"].eq(
        "AI_provisional"
    ).all()

    summary = (
        summary.set_index("model")
        .loc[MODEL_ORDER]
        .reset_index()
    )

    coverage = (
        coverage.set_index("user_id")
        .loc[list(PROFILE_NAMES)]
        .reset_index()
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    grouped_metric_chart(
        summary,
        metric="precision",
        title="Precision Comparison Across Models",
        ylabel="Precision (%)",
        filename="01_precision_comparison",
    )

    grouped_metric_chart(
        summary,
        metric="recall",
        title="Candidate-Pool Recall Comparison",
        ylabel="Recall (%)",
        filename="02_recall_comparison",
    )

    grouped_metric_chart(
        summary,
        metric="ndcg",
        title="Ranking Quality Comparison",
        ylabel="NDCG (%)",
        filename="03_ndcg_comparison",
    )

    plot_mrr(summary)
    plot_graph_ablation(ablation)
    plot_graph_coverage(coverage)
    plot_rank_movement(ranked)

    png_files = list(OUTPUT.glob("*.png"))
    pdf_files = list(OUTPUT.glob("*.pdf"))

    checks = {
        "Seven PNG figures": len(png_files) == 7,
        "Seven PDF figures": len(pdf_files) == 7,
        "All files non-empty": all(
            path.stat().st_size > 0
            for path in png_files + pdf_files
        ),
        "Matching PNG and PDF filenames": (
            {path.stem for path in png_files}
            == {path.stem for path in pdf_files}
        ),
    }

    print("\n=== FIGURE VALIDATION ===")

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    assert all(checks.values())

    print(
        "\nValidation:",
        f"{sum(checks.values())}/{len(checks)}",
    )

    print("PNG figures:", len(png_files))
    print("PDF figures:", len(pdf_files))

    print(
        "\nOutput:",
        OUTPUT.relative_to(ROOT),
    )

    print(
        "\nSCIENTIFIC VISUALIZATION "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
