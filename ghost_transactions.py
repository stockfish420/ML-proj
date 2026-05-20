"""
Ghost Transactions - Spotting financial behaviour that defies all patterns.

Run:
    python ghost_transactions.py

Expected dataset:
    creditcard.csv in the project root, archive/creditcard.csv, or another
    nested folder under the project root.
"""

from pathlib import Path
import os
import subprocess
import sys
import warnings

PROJECT_ROOT = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

if (
    VENV_PYTHON.exists()
    and Path(sys.executable).resolve() != VENV_PYTHON.resolve()
    and os.environ.get("GHOST_TRANSACTIONS_BOOTSTRAPPED") != "1"
):
    os.environ["GHOST_TRANSACTIONS_BOOTSTRAPPED"] = "1"
    raise SystemExit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve())]))

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
SAMPLE_SIZE = 10_000
OUTPUT_DIR = PROJECT_ROOT / "output"


np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", context="notebook")
warnings.filterwarnings("ignore", category=FutureWarning)


def find_dataset_path() -> Path:
    """Find creditcard.csv in the expected local project locations."""
    candidates = [
        PROJECT_ROOT / "creditcard.csv",
        PROJECT_ROOT / "archive" / "creditcard.csv",
    ]

    for path in candidates:
        if path.exists():
            return path

    matches = sorted(PROJECT_ROOT.rglob("creditcard.csv"))
    if matches:
        return matches[0]

    raise FileNotFoundError(
        "creditcard.csv was not found. Place it in the project root or archive/."
    )


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save a matplotlib figure to the output directory."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {output_path}")


def clean_output_dir() -> None:
    """Keep the output folder focused on the simple final deliverables."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    for path in OUTPUT_DIR.iterdir():
        if path.is_file():
            path.unlink()


def log(message: object = "", report_lines: list[str] | None = None) -> None:
    """Print a message and optionally append it to the text report."""
    text = str(message)
    print(text)
    if report_lines is not None:
        report_lines.append(text)


def choose_elbow_k(k_values: list[int], inertias: list[float]) -> int:
    """
    Pick the elbow as the point with the largest distance from the line
    connecting the first and last points on the inertia curve.
    """
    points = np.column_stack([k_values, inertias]).astype(float)
    start = points[0]
    end = points[-1]
    line = end - start

    if np.allclose(line, 0):
        return k_values[0]

    vectors = start - points
    cross_magnitude = line[0] * vectors[:, 1] - line[1] * vectors[:, 0]
    distances = np.abs(cross_magnitude / np.linalg.norm(line))
    return int(k_values[int(np.argmax(distances))])


def safe_silhouette_score(
    features: np.ndarray | pd.DataFrame,
    labels: np.ndarray,
    sample_size: int = 5_000,
) -> float:
    """Calculate a resource-friendly silhouette score when valid."""
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(labels) <= len(unique_labels):
        return np.nan

    actual_sample_size = min(sample_size, len(labels))
    return float(
        silhouette_score(
            features,
            labels,
            sample_size=actual_sample_size,
            random_state=RANDOM_STATE,
        )
    )


def add_value_labels(ax: plt.Axes) -> None:
    """Add count labels above bars in a bar plot."""
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=3)


def plot_class_imbalance(df: pd.DataFrame) -> None:
    class_counts = df["Class"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#2a9d8f", "#e76f51"]
    class_counts.plot(kind="bar", color=colors, ax=ax)
    ax.set_title("Class Imbalance in Credit Card Transactions")
    ax.set_xlabel("Class (0 = Legitimate, 1 = Fraud)")
    ax.set_ylabel("Number of Transactions")
    ax.set_xticklabels(["Legitimate", "Fraud"], rotation=0)
    ax.legend(
        handles=[
            Patch(facecolor=colors[0], label="Legitimate"),
            Patch(facecolor=colors[1], label="Fraud"),
        ],
        title="Transaction Class",
    )
    add_value_labels(ax)
    save_figure(fig, "01_class_imbalance.png")


def plot_amount_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(
        np.log1p(df["Amount"]),
        bins=80,
        kde=True,
        color="#457b9d",
        label="All transactions",
        ax=ax,
    )
    ax.set_title("Amount Distribution")
    ax.set_xlabel("log1p(Amount)")
    ax.set_ylabel("Transaction Count")
    ax.legend(title="Series")
    save_figure(fig, "02_amount_distribution.png")


def plot_time_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(
        df["Time"] / 3600,
        bins=80,
        kde=True,
        color="#1d3557",
        label="All transactions",
        ax=ax,
    )
    ax.set_title("Time Distribution")
    ax.set_xlabel("Time Since First Transaction (hours)")
    ax.set_ylabel("Transaction Count")
    ax.legend(title="Series")
    save_figure(fig, "03_time_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    corr_columns = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    corr = df[corr_columns].corr()

    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        corr,
        cmap="vlag",
        center=0,
        linewidths=0.2,
        cbar_kws={"label": "Correlation"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap: V1-V28 + Amount")
    ax.set_xlabel("Features")
    ax.set_ylabel("Features")
    save_figure(fig, "04_correlation_heatmap.png")


def plot_pca_by_class(pca_df: pd.DataFrame, filename: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    class_styles = {
        0: ("#2a9d8f", "Legitimate (0)"),
        1: ("#e76f51", "Fraud (1)"),
    }

    for class_value, (color, label) in class_styles.items():
        subset = pca_df[pca_df["Class"] == class_value]
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            s=18,
            alpha=0.65,
            color=color,
            label=label,
            edgecolors="none",
        )

    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(title="Ground Truth Class")
    save_figure(fig, filename)


def plot_elbow_curve(k_values: list[int], inertias: list[float], optimal_k: int) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_values, inertias, marker="o", linewidth=2, label="KMeans inertia")
    ax.axvline(
        optimal_k,
        color="#e76f51",
        linestyle="--",
        linewidth=2,
        label=f"Baseline k = {optimal_k}",
    )
    ax.set_title("KMeans Elbow Method: Weak Elbow")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia")
    ax.legend(title="KMeans Baseline")
    save_figure(fig, "06_kmeans_elbow_curve.png")


def plot_pca_by_kmeans(pca_df: pd.DataFrame, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    cluster_ids = sorted(pca_df["KMeans_Cluster"].unique())
    palette = sns.color_palette("tab10", n_colors=max(len(cluster_ids), 1))

    for color, cluster_id in zip(palette, cluster_ids):
        subset = pca_df[pca_df["KMeans_Cluster"] == cluster_id]
        label = f"Cluster {cluster_id}"
        if "KMeans_Interpretation" in subset:
            label = f"{cluster_id}: {subset['KMeans_Interpretation'].iloc[0]}"
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            s=18,
            alpha=0.65,
            color=color,
            label=label,
            edgecolors="none",
        )

    ax.set_title("PCA Projection Colored by KMeans Clusters")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(title="KMeans Cluster", fontsize=8)
    save_figure(fig, filename)


def draw_dbscan_scatter(ax: plt.Axes, pca_df: pd.DataFrame, title: str) -> None:
    non_noise = pca_df["DBSCAN_Label"] != -1
    noise = pca_df["DBSCAN_Label"] == -1

    if non_noise.any():
        ax.scatter(
            pca_df.loc[non_noise, "PC1"],
            pca_df.loc[non_noise, "PC2"],
            color="#6c757d",
            s=18,
            alpha=0.45,
            label="Clustered transactions",
            edgecolors="none",
        )

    if noise.any():
        ax.scatter(
            pca_df.loc[noise, "PC1"],
            pca_df.loc[noise, "PC2"],
            s=28,
            alpha=0.9,
            color="red",
            marker="x",
            linewidths=1.0,
            label="Ghost (-1)",
        )

    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(title="DBSCAN Result")


def plot_pca_by_dbscan(pca_df: pd.DataFrame, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    draw_dbscan_scatter(ax, pca_df, "PCA Projection Colored by DBSCAN Labels")
    save_figure(fig, filename)


def plot_amount_kde_on_axis(
    ax: plt.Axes,
    normal_df: pd.DataFrame,
    fraud_df: pd.DataFrame,
    ghost_df: pd.DataFrame,
) -> None:
    groups = [
        ("Normal legitimate non-ghost", normal_df["Amount"], "#2a9d8f"),
        ("Ground-truth fraud", fraud_df["Amount"], "#e76f51"),
        ("Ghost transactions", ghost_df["Amount"], "red"),
    ]

    for label, values, color in groups:
        transformed = np.log1p(values.dropna())
        if len(transformed) > 1 and transformed.nunique() > 1:
            sns.kdeplot(
                transformed,
                ax=ax,
                color=color,
                linewidth=2,
                label=label,
                warn_singular=False,
            )
        elif len(transformed) == 1:
            ax.axvline(
                transformed.iloc[0],
                color=color,
                linewidth=2,
                label=f"{label} (single point)",
            )

    ax.set_title("Amount Distribution: Ghost vs Normal vs Fraud")
    ax.set_xlabel("log1p(Amount)")
    ax.set_ylabel("Density")
    ax.legend(title="Transaction Group")


def plot_amount_kde(
    normal_df: pd.DataFrame,
    fraud_df: pd.DataFrame,
    ghost_df: pd.DataFrame,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_amount_kde_on_axis(ax, normal_df, fraud_df, ghost_df)
    save_figure(fig, "09_amount_kde_ghost_normal_fraud.png")


def plot_time_histogram_on_axis(
    ax: plt.Axes,
    ghost_df: pd.DataFrame,
    other_df: pd.DataFrame,
) -> None:
    bins = np.arange(0, 25, 1)

    if not other_df.empty:
        sns.histplot(
            other_df["HourOfDay"],
            bins=bins,
            stat="density",
            element="step",
            fill=False,
            linewidth=2,
            color="#457b9d",
            label="Other transactions",
            ax=ax,
        )

    if not ghost_df.empty:
        sns.histplot(
            ghost_df["HourOfDay"],
            bins=bins,
            stat="density",
            alpha=0.45,
            color="red",
            label="Ghost transactions",
            ax=ax,
        )

    ax.set_title("Time-of-Day Distribution: Ghosts vs Others")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Density")
    ax.set_xticks(np.arange(0, 25, 4))
    ax.legend(title="Transaction Group")


def plot_time_histogram(ghost_df: pd.DataFrame, other_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_time_histogram_on_axis(ax, ghost_df, other_df)
    save_figure(fig, "10_time_histogram_ghost_vs_others.png")


def plot_ghost_class_pie_on_axis(ax: plt.Axes, ghost_df: pd.DataFrame) -> None:
    ax.set_title("Class Breakdown of Ghost Transactions")
    ax.set_xlabel("Ground Truth Class")
    ax.set_ylabel("Share of Ghosts")

    if ghost_df.empty:
        ax.text(
            0.5,
            0.5,
            "No ghost transactions found",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.legend(handles=[Patch(facecolor="white", label="No ghosts")])
        return

    counts = ghost_df["Class"].value_counts().reindex([0, 1], fill_value=0)
    labels = ["Legitimate (0)", "Fraud (1)"]
    colors = ["#2a9d8f", "#e76f51"]
    wedges, _, _ = ax.pie(
        counts,
        labels=None,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
        textprops={"fontsize": 9},
    )
    ax.legend(wedges, labels, title="Class", loc="best")


def plot_ghost_class_pie(ghost_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_ghost_class_pie_on_axis(ax, ghost_df)
    save_figure(fig, "11_ghost_class_breakdown_pie.png")


def interpret_kmeans_clusters(cluster_profile: pd.DataFrame) -> dict[int, str]:
    """Create human-readable labels from simple Amount and Time summaries."""
    labels: dict[int, str] = {}

    largest_cluster = cluster_profile["size"].idxmax()
    highest_amount_cluster = cluster_profile["mean_amount"].idxmax()
    lowest_amount_cluster = cluster_profile["mean_amount"].idxmin()
    latest_time_cluster = cluster_profile["mean_time_hours"].idxmax()
    earliest_time_cluster = cluster_profile["mean_time_hours"].idxmin()

    for cluster_id in cluster_profile.index:
        descriptors: list[str] = []
        if cluster_id == largest_cluster:
            descriptors.append("Normal Cluster")
        if cluster_id == highest_amount_cluster:
            descriptors.append("High Value Cluster")
        if cluster_id == lowest_amount_cluster:
            descriptors.append("Low Amount Cluster")
        if cluster_id == latest_time_cluster:
            descriptors.append("Late Time Cluster")
        if cluster_id == earliest_time_cluster:
            descriptors.append("Early Time Cluster")
        if not descriptors:
            descriptors.append("Mixed Behaviour Cluster")

        labels[int(cluster_id)] = " / ".join(dict.fromkeys(descriptors))

    return labels


def create_dashboard(
    pca_df: pd.DataFrame,
    k_values: list[int],
    inertias: list[float],
    optimal_k: int,
    normal_df: pd.DataFrame,
    fraud_df: pd.DataFrame,
    ghost_df: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))

    ax = axes[0, 0]
    for class_value, color, label in [
        (0, "#2a9d8f", "Legitimate (0)"),
        (1, "#e76f51", "Fraud (1)"),
    ]:
        subset = pca_df[pca_df["Class"] == class_value]
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            s=14,
            alpha=0.65,
            color=color,
            label=label,
            edgecolors="none",
        )
    ax.set_title("PCA by Ground Truth Class")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(title="Class")

    ax = axes[0, 1]
    cluster_ids = sorted(pca_df["KMeans_Cluster"].unique())
    palette = sns.color_palette("tab10", n_colors=max(len(cluster_ids), 1))
    for color, cluster_id in zip(palette, cluster_ids):
        subset = pca_df[pca_df["KMeans_Cluster"] == cluster_id]
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            s=14,
            alpha=0.65,
            color=color,
            label=f"Cluster {cluster_id}",
            edgecolors="none",
        )
    ax.set_title("PCA by KMeans Clusters")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(title="KMeans")

    draw_dbscan_scatter(axes[0, 2], pca_df, "PCA by DBSCAN Labels")

    ax = axes[1, 0]
    ax.plot(k_values, inertias, marker="o", linewidth=2, label="KMeans inertia")
    ax.axvline(
        optimal_k,
        color="#e76f51",
        linestyle="--",
        linewidth=2,
        label=f"Baseline k = {optimal_k}",
    )
    ax.set_title("KMeans Elbow Curve: Weak Elbow")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia")
    ax.legend(title="KMeans Baseline")

    plot_amount_kde_on_axis(axes[1, 1], normal_df, fraud_df, ghost_df)
    plot_ghost_class_pie_on_axis(axes[1, 2], ghost_df)

    save_figure(fig, "ghost_transactions_dashboard.png")


def main() -> None:
    clean_output_dir()
    report_lines: list[str] = []

    dataset_path = find_dataset_path()

    # ------------------------------------------------------------------
    # STEP 1 - DATA LOADING & EDA
    # ------------------------------------------------------------------
    log("STEP 1 - DATA LOADING & EDA", report_lines)
    log(f"Dataset path: {dataset_path}", report_lines)

    df = pd.read_csv(dataset_path)
    log(f"Rows and columns: {df.shape[0]:,} rows, {df.shape[1]} columns", report_lines)
    log(f"Missing values found: {int(df.isnull().sum().sum())}", report_lines)
    log("Class distribution in full dataset:", report_lines)
    class_distribution = pd.DataFrame(
        {
            "count": df["Class"].value_counts().sort_index(),
            "percentage": df["Class"].value_counts(normalize=True).sort_index() * 100,
        }
    )
    log(class_distribution.to_string(), report_lines)

    # ------------------------------------------------------------------
    # STEP 2 - PREPROCESSING
    # ------------------------------------------------------------------
    log("\nSTEP 2 - PREPROCESSING", report_lines)
    sample_n = min(SAMPLE_SIZE, len(df))

    if sample_n < len(df):
        sample_df, _ = train_test_split(
            df,
            train_size=sample_n,
            stratify=df["Class"],
            random_state=RANDOM_STATE,
        )
    else:
        sample_df = df.copy()

    sample_df = sample_df.reset_index(drop=True)
    ground_truth = sample_df["Class"].copy()
    feature_columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    scaled_features = sample_df[feature_columns].copy()

    scaler = StandardScaler()
    scaled_features[["Time", "Amount"]] = scaler.fit_transform(
        scaled_features[["Time", "Amount"]]
    )
    x_scaled = scaled_features.to_numpy()

    log(f"Stratified sample shape used for clustering: {sample_df.shape}", report_lines)
    log("Ground truth labels saved separately as ground_truth.", report_lines)
    log("Class distribution in sample:", report_lines)
    log(ground_truth.value_counts().sort_index().to_string(), report_lines)

    # ------------------------------------------------------------------
    # STEP 3 - PCA FOR VISUALIZATION
    # ------------------------------------------------------------------
    log("\nSTEP 3 - PCA FOR VISUALIZATION", report_lines)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_components = pca.fit_transform(x_scaled)

    pca_df = pd.DataFrame(pca_components, columns=["PC1", "PC2"])
    pca_df["Class"] = ground_truth.to_numpy()
    pca_df["Amount"] = sample_df["Amount"].to_numpy()
    pca_df["Time"] = sample_df["Time"].to_numpy()
    pca_df["HourOfDay"] = (pca_df["Time"] / 3600) % 24

    explained_variance = pca.explained_variance_ratio_
    log(
        "PCA explained variance ratio: "
        f"PC1={explained_variance[0]:.4f}, PC2={explained_variance[1]:.4f}",
        report_lines,
    )

    # ------------------------------------------------------------------
    # STEP 4 - K-MEANS CLUSTERING
    # ------------------------------------------------------------------
    log("\nSTEP 4 - K-MEANS CLUSTERING", report_lines)
    k_values = list(range(2, 11))
    inertias: list[float] = []

    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        model.fit(x_scaled)
        inertias.append(float(model.inertia_))

    optimal_k = choose_elbow_k(k_values, inertias)
    log(
        f"KMeans baseline k = {optimal_k}. The elbow is weak, so KMeans is used "
        "mainly as a comparison method.",
        report_lines,
    )

    kmeans = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10)
    kmeans_labels = kmeans.fit_predict(x_scaled)
    pca_df["KMeans_Cluster"] = kmeans_labels
    sample_df["KMeans_Cluster"] = kmeans_labels

    cluster_profile = (
        sample_df.groupby("KMeans_Cluster")
        .agg(
            size=("Class", "size"),
            mean_amount=("Amount", "mean"),
            median_amount=("Amount", "median"),
            mean_time=("Time", "mean"),
            mean_time_hours=("Time", lambda values: values.mean() / 3600),
            fraud_rate=("Class", "mean"),
        )
        .sort_index()
    )
    cluster_labels = interpret_kmeans_clusters(cluster_profile)
    cluster_profile["interpretation"] = cluster_profile.index.map(cluster_labels)
    pca_df["KMeans_Interpretation"] = pca_df["KMeans_Cluster"].map(cluster_labels)
    sample_df["KMeans_Interpretation"] = sample_df["KMeans_Cluster"].map(cluster_labels)

    simple_cluster_profile = cluster_profile[
        ["size", "mean_amount", "fraud_rate", "interpretation"]
    ].copy()
    simple_cluster_profile["fraud_rate"] = simple_cluster_profile["fraud_rate"] * 100
    simple_cluster_profile = simple_cluster_profile.rename(
        columns={
            "size": "transactions",
            "mean_amount": "average_amount",
            "fraud_rate": "fraud_percent",
        }
    )
    log("\nKMeans clusters in simple words:", report_lines)
    log(simple_cluster_profile.round(2).to_string(), report_lines)

    # ------------------------------------------------------------------
    # STEP 5 - DBSCAN CLUSTERING (CORE OF PROJECT)
    # ------------------------------------------------------------------
    log("\nSTEP 5 - DBSCAN CLUSTERING (CORE OF PROJECT)", report_lines)
    dbscan = DBSCAN(eps=2.5, min_samples=5, n_jobs=1)
    dbscan_labels = dbscan.fit_predict(x_scaled)

    pca_df["DBSCAN_Label"] = dbscan_labels
    sample_df["DBSCAN_Label"] = dbscan_labels
    pca_df["IsGhost"] = pca_df["DBSCAN_Label"] == -1
    sample_df["IsGhost"] = sample_df["DBSCAN_Label"] == -1
    sample_df["PC1"] = pca_df["PC1"].to_numpy()
    sample_df["PC2"] = pca_df["PC2"].to_numpy()
    sample_df["HourOfDay"] = (sample_df["Time"] / 3600) % 24

    dbscan_cluster_count = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    ghost_count = int((dbscan_labels == -1).sum())
    ghost_percentage = ghost_count / len(sample_df) * 100
    ghost_df = sample_df[sample_df["IsGhost"]].copy()

    log(f"Total DBSCAN clusters found (excluding noise): {dbscan_cluster_count}", report_lines)
    log(f"Total noise points (-1), treated as Ghost Transactions: {ghost_count}", report_lines)
    log(f"Percentage of sample that are ghosts: {ghost_percentage:.2f}%", report_lines)

    ghost_simple_columns = [
        "Time",
        "HourOfDay",
        "Amount",
        "Class",
        "KMeans_Cluster",
        "DBSCAN_Label",
        "PC1",
        "PC2",
    ]
    ghost_df[ghost_simple_columns].to_csv(
        OUTPUT_DIR / "ghost_transactions.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # STEP 6 - GHOST TRANSACTION DEEP DIVE ANALYSIS
    # ------------------------------------------------------------------
    log("\nSTEP 6 - GHOST TRANSACTION DEEP DIVE ANALYSIS", report_lines)
    normal_non_ghost_df = sample_df[
        (sample_df["Class"] == 0) & (~sample_df["IsGhost"])
    ].copy()
    fraud_df = sample_df[sample_df["Class"] == 1].copy()
    other_df = sample_df[~sample_df["IsGhost"]].copy()

    log("\nSimple Amount comparison:", report_lines)
    amount_summary = pd.DataFrame(
        {
            "group": [
                "Normal legitimate non-ghost",
                "Ground-truth fraud",
                "Ghost transactions",
            ],
            "average_amount": [
                normal_non_ghost_df["Amount"].mean(),
                fraud_df["Amount"].mean(),
                ghost_df["Amount"].mean(),
            ],
            "median_amount": [
                normal_non_ghost_df["Amount"].median(),
                fraud_df["Amount"].median(),
                ghost_df["Amount"].median(),
            ],
        }
    )
    log(amount_summary.round(2).to_string(index=False), report_lines)

    log("\nSimple Time comparison:", report_lines)
    time_summary = pd.DataFrame(
        {
            "group": ["Other transactions", "Ghost transactions"],
            "average_hour_of_day": [
                other_df["HourOfDay"].mean(),
                ghost_df["HourOfDay"].mean(),
            ],
            "middle_80_percent_hours": [
                f"{other_df['HourOfDay'].quantile(0.10):.2f}-{other_df['HourOfDay'].quantile(0.90):.2f}",
                f"{ghost_df['HourOfDay'].quantile(0.10):.2f}-{ghost_df['HourOfDay'].quantile(0.90):.2f}",
            ],
        }
    )
    log(time_summary.round(2).to_string(index=False), report_lines)

    log("\nc) Class breakdown of Ghost Transactions:", report_lines)
    sample_fraud_count = int(sample_df["Class"].sum())
    sample_fraud_percentage = float(sample_df["Class"].mean() * 100)
    ghost_fraud_count = int(ghost_df["Class"].sum())

    if ghost_df.empty:
        ghost_class_breakdown = pd.DataFrame(
            {"count": [0, 0], "percentage": [0.0, 0.0]},
            index=pd.Index([0, 1], name="Class"),
        )
        ghost_fraud_percentage = np.nan
    else:
        ghost_class_counts = ghost_df["Class"].value_counts().reindex([0, 1], fill_value=0)
        ghost_class_breakdown = pd.DataFrame(
            {
                "count": ghost_class_counts,
                "percentage": ghost_class_counts / len(ghost_df) * 100,
            }
        )
        ghost_fraud_percentage = float(ghost_class_breakdown.loc[1, "percentage"])

    fraud_enrichment = (
        np.nan
        if np.isnan(ghost_fraud_percentage) or sample_fraud_percentage == 0
        else ghost_fraud_percentage / sample_fraud_percentage
    )
    fraud_capture_rate = (
        np.nan
        if sample_fraud_count == 0
        else ghost_fraud_count / sample_fraud_count * 100
    )

    log(ghost_class_breakdown.to_string(), report_lines)
    log(
        "\nImportant finding: ghosts captured "
        f"{ghost_fraud_count} of {sample_fraud_count} fraud cases "
        f"({fraud_capture_rate:.2f}%).",
        report_lines,
    )
    log(
        "Fraud rate in ghosts is "
        f"{ghost_fraud_percentage:.2f}% versus {sample_fraud_percentage:.2f}% "
        f"in the full sample, about {fraud_enrichment:.1f}x higher.",
        report_lines,
    )

    log("\nd) Simple feature comparison:", report_lines)
    comparison_columns = [f"V{i}" for i in range(1, 11)] + ["Amount", "Time"]
    normal_cluster_id = int(cluster_profile["size"].idxmax())
    normal_cluster_df = sample_df[sample_df["KMeans_Cluster"] == normal_cluster_id]

    feature_comparison = pd.DataFrame(
        {
            "Normal cluster points": normal_cluster_df[comparison_columns].mean(),
            "Fraud points": fraud_df[comparison_columns].mean(),
            "Ghost points": ghost_df[comparison_columns].mean(),
        }
    ).T
    easy_feature_comparison = feature_comparison[["Amount", "Time"]].rename(
        columns={"Amount": "average_amount", "Time": "average_time_seconds"}
    )
    log(easy_feature_comparison.round(2).to_string(), report_lines)

    log("\ne) Silhouette scores:", report_lines)
    kmeans_silhouette = safe_silhouette_score(x_scaled, kmeans_labels)
    dbscan_mask = dbscan_labels != -1
    if dbscan_mask.sum() > 1:
        dbscan_silhouette = safe_silhouette_score(
            x_scaled[dbscan_mask],
            dbscan_labels[dbscan_mask],
        )
    else:
        dbscan_silhouette = np.nan

    log(f"KMeans silhouette score: {kmeans_silhouette:.4f}", report_lines)
    if np.isnan(dbscan_silhouette):
        log(
            "DBSCAN silhouette score: N/A "
            "(requires at least two non-noise clusters)",
            report_lines,
        )
    else:
        log(
            "DBSCAN silhouette score excluding noise: "
            f"{dbscan_silhouette:.4f}",
            report_lines,
        )

    # ------------------------------------------------------------------
    # STEP 7 - ALGORITHM COMPARISON TABLE
    # ------------------------------------------------------------------
    log("\nSTEP 7 - ALGORITHM COMPARISON TABLE", report_lines)

    def format_score(score: float) -> str:
        return "N/A" if np.isnan(score) else f"{score:.2f}"

    comparison_table = pd.DataFrame(
        {
            "Metric": [
                "Number of clusters",
                "Handles noise?",
                "Ghost points found",
                "% of dataset as ghosts",
                "Silhouette Score",
                "Fraud in ghosts",
                "Fraud cases captured",
            ],
            "K-Means": [
                str(optimal_k),
                "No",
                "N/A",
                "N/A",
                format_score(kmeans_silhouette),
                "N/A",
                "N/A",
            ],
            "DBSCAN": [
                str(dbscan_cluster_count),
                "Yes",
                f"{ghost_count} points",
                f"{ghost_percentage:.2f}%",
                format_score(dbscan_silhouette),
                "N/A"
                if np.isnan(ghost_fraud_percentage)
                else f"{ghost_fraud_percentage:.2f}%",
                "N/A"
                if np.isnan(fraud_capture_rate)
                else f"{ghost_fraud_count} of {sample_fraud_count} ({fraud_capture_rate:.2f}%)",
            ],
        }
    )
    log(comparison_table.to_string(index=False), report_lines)
    comparison_table.to_csv(OUTPUT_DIR / "algorithm_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # STEP 8 - FINAL VISUALIZATION DASHBOARD
    # ------------------------------------------------------------------
    log("\nSTEP 8 - FINAL VISUALIZATION DASHBOARD", report_lines)
    create_dashboard(
        pca_df,
        k_values,
        inertias,
        optimal_k,
        normal_non_ghost_df,
        fraud_df,
        ghost_df,
    )

    # ------------------------------------------------------------------
    # STEP 9 - CONCLUSIONS
    # ------------------------------------------------------------------
    log("\nSTEP 9 - CONCLUSIONS", report_lines)
    if ghost_df.empty:
        ghost_amount_relation = "unavailable"
        ghost_time_range = "N/A"
    else:
        ghost_mean_amount = ghost_df["Amount"].mean()
        normal_mean_amount = normal_non_ghost_df["Amount"].mean()
        ghost_amount_relation = (
            "higher" if ghost_mean_amount > normal_mean_amount else "lower"
        )
        ghost_time_start = ghost_df["HourOfDay"].quantile(0.10)
        ghost_time_end = ghost_df["HourOfDay"].quantile(0.90)
        ghost_time_range = (
            f"{ghost_time_start:.2f}-{ghost_time_end:.2f} hour-of-day "
            "(10th-90th percentile)"
        )

    conclusion_lines = [
        "=== GHOST TRANSACTION ANALYSIS - KEY FINDINGS ===",
        f"1. Total transactions analysed: {len(sample_df)}",
        f"2. KMeans was used as a baseline with k={optimal_k}; the elbow was weak.",
        f"3. DBSCAN found {ghost_count} Ghost Transactions ({ghost_percentage:.2f}% of the sample).",
        "4. Of ghost transactions, "
        + (
            "N/A were labelled fraud in ground truth"
            if np.isnan(ghost_fraud_percentage)
            else f"{ghost_fraud_percentage:.2f}% were labelled fraud in ground truth"
        ),
        "5. Ghosts captured "
        + (
            "N/A of the fraud cases"
            if np.isnan(fraud_capture_rate)
            else f"{ghost_fraud_count} of {sample_fraud_count} fraud cases ({fraud_capture_rate:.2f}%)"
        ),
        "6. Fraud was about "
        + (
            "N/A times more concentrated in ghosts"
            if np.isnan(fraud_enrichment)
            else f"{fraud_enrichment:.1f}x more concentrated in ghosts than in the full sample"
        ),
        f"7. Ghost transactions show {ghost_amount_relation} mean Amount than normal",
        f"8. Ghost transactions are concentrated in Time range: {ghost_time_range}",
        "9. Conclusion: Ghost Transactions are best explained as an anomaly review "
        "group. They are not automatically fraud, but they contain a much higher "
        "share of fraud and catch most fraud cases in the sample.",
    ]

    for line in conclusion_lines:
        log(line, report_lines)

    log("\nSaved outputs:", report_lines)
    log("1. ghost_transactions_dashboard.png - one-page visual summary", report_lines)
    log("2. professor_summary.txt - short written explanation", report_lines)
    log("3. algorithm_comparison.csv - KMeans vs DBSCAN table", report_lines)
    log("4. ghost_transactions.csv - simplified list of ghost transactions", report_lines)

    report_path = OUTPUT_DIR / "professor_summary.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    log(f"\nSaved text report: {report_path}")


if __name__ == "__main__":
    main()
