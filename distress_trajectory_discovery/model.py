"""Unsupervised Machine Learning pipeline for Distress Trajectory Discovery.

Implements trajectory centering, StandardScaler normalization, K-Means clustering
(k=4), PCA 2D projection, automatic centroid-based cluster interpretation,
individual trajectory prediction, outcome separation analysis, earliest
separable timepoint evaluation, and Week-8 quantile baseline comparison.

IMPORTANT:
- Synthetic pattern labels (`synthetic_pattern`) and follow-up outcomes
  (`follow_up_outcome`) and `age` are NEVER used as clustering inputs.
- Only the 8 centered & scaled weekly distress scores are used by K-Means.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
N_CLUSTERS = 4
N_WEEKS = 8
WEEK_COLUMNS = [f"week_{w}" for w in range(1, N_WEEKS + 1)]
SEPARATION_THRESHOLD = 0.38

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "distress_trajectory_data.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


def load_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the synthetic distress trajectory CSV dataset and validate schema."""
    df = pd.read_csv(data_path)
    required = {"individual_id", "age", *WEEK_COLUMNS, "follow_up_outcome"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df[WEEK_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains missing values in weekly distress scores.")
    return df


def center_trajectories(weekly_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center each individual's weekly trajectory around their own 8-week mean.

    Centering isolates the trajectory *shape* (rising, falling, stable, or
    fluctuating) from an individual's baseline severity level.

    Returns:
        centered: Array of shape (n_samples, n_weeks) with zero-mean rows.
        row_means: Array of shape (n_samples, 1) containing each individual's mean.
    """
    scores = np.asarray(weekly_scores, dtype=float)
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)
    row_means = np.mean(scores, axis=1, keepdims=True)
    centered = scores - row_means
    return centered, row_means


def validate_individual_inputs(age: Any, weekly_scores: list[Any] | np.ndarray) -> tuple[int, np.ndarray]:
    """Validate age (18-80) and 8 weekly distress scores (0-10)."""
    try:
        age_int = int(age)
    except (TypeError, ValueError) as exc:
        raise ValueError("Age must be a valid integer between 18 and 80.") from exc
    if not (18 <= age_int <= 80):
        raise ValueError("Age must be between 18 and 80.")

    if weekly_scores is None or len(weekly_scores) != N_WEEKS:
        raise ValueError(f"Exactly {N_WEEKS} weekly distress scores are required.")

    try:
        scores_arr = np.asarray(weekly_scores, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All weekly distress scores must be numeric values.") from exc

    if not np.all(np.isfinite(scores_arr)):
        raise ValueError("Weekly distress scores cannot be NaN or infinite.")
    if np.any(scores_arr < 0.0) or np.any(scores_arr > 10.0):
        raise ValueError("Each weekly distress score must be between 0 and 10.")

    return age_int, scores_arr


def describe_clusters(
    df: pd.DataFrame,
    cluster_ids: np.ndarray,
    scaler: StandardScaler,
    kmeans: KMeans,
) -> dict[int, dict[str, Any]]:
    """Automatically characterize and name discovered clusters from centroids.

    Never assumes K-Means cluster IDs correspond to fixed trajectory types.
    Inspects each centroid's slope, net shift, and volatility (std/range) in
    centered score units to assign accurate, unique trajectory descriptions.
    """
    # Inverse-transform centroids from standardized space back to centered score units
    centroids_centered = scaler.inverse_transform(kmeans.cluster_centers_)
    weeks_idx = np.arange(N_WEEKS, dtype=float)
    total_n = len(df)

    stats: dict[int, dict[str, Any]] = {}
    for cid in range(kmeans.n_clusters):
        mask = cluster_ids == cid
        cluster_df = df.loc[mask]
        raw_avg_traj = cluster_df[WEEK_COLUMNS].mean(axis=0).to_numpy(dtype=float)
        centroid = centroids_centered[cid]
        slope = float(np.polyfit(weeks_idx, centroid, 1)[0])
        net_change = float(centroid[-1] - centroid[0])
        volatility_std = float(np.std(centroid))
        amplitude = float(np.max(centroid) - np.min(centroid))
        raw_mean = float(cluster_df[WEEK_COLUMNS].values.mean())

        stats[cid] = {
            "cluster_id": cid,
            "size": int(mask.sum()),
            "percentage": float(100.0 * mask.sum() / total_n),
            "centroid_centered": centroid,
            "raw_avg_trajectory": raw_avg_traj,
            "raw_mean": raw_mean,
            "slope": slope,
            "net_change": net_change,
            "volatility_std": volatility_std,
            "amplitude": amplitude,
        }

    # Dynamic 1-to-1 centroid-based role assignment (label-permutation invariant)
    remaining = set(stats.keys())

    # 1. Strongest upward trend -> Increasing Distress
    inc_id = max(remaining, key=lambda c: stats[c]["slope"])
    remaining.remove(inc_id)

    # 2. Strongest downward trend -> Decreasing Distress
    dec_id = min(remaining, key=lambda c: stats[c]["slope"])
    remaining.remove(dec_id)

    # 3. Among the two non-trending clusters, higher volatility -> Fluctuating, lower -> Stable
    rem_sorted = sorted(remaining, key=lambda c: stats[c]["volatility_std"])
    stable_id = rem_sorted[0]
    fluct_id = rem_sorted[1]

    role_meta = {
        inc_id: {
            "name": "Increasing Distress",
            "short_label": "Increasing",
            "color": "#EF4444",
            "explanation": (
                f"Centroid rises steadily from Week 1 ({stats[inc_id]['raw_avg_trajectory'][0]:.2f}) "
                f"to Week 8 ({stats[inc_id]['raw_avg_trajectory'][-1]:.2f}), with a positive weekly slope "
                f"of +{stats[inc_id]['slope']:.2f}/week (net shift +{stats[inc_id]['net_change']:.2f})."
            ),
        },
        dec_id: {
            "name": "Decreasing Distress",
            "short_label": "Decreasing",
            "color": "#10B981",
            "explanation": (
                f"Centroid declines steadily from Week 1 ({stats[dec_id]['raw_avg_trajectory'][0]:.2f}) "
                f"to Week 8 ({stats[dec_id]['raw_avg_trajectory'][-1]:.2f}), with a negative weekly slope "
                f"of {stats[dec_id]['slope']:.2f}/week (net shift {stats[dec_id]['net_change']:.2f})."
            ),
        },
        stable_id: {
            "name": "Stable Low Distress" if stats[stable_id]["raw_mean"] < 4.5 else "Stable Distress",
            "short_label": "Stable",
            "color": "#3B82F6",
            "explanation": (
                f"Centroid remains flat with minimal week-to-week deviation "
                f"(centroid std {stats[stable_id]['volatility_std']:.2f}, range {stats[stable_id]['amplitude']:.2f}), "
                f"averaging {stats[stable_id]['raw_mean']:.2f} across the 8 weeks."
            ),
        },
        fluct_id: {
            "name": "Fluctuating Distress",
            "short_label": "Fluctuating",
            "color": "#8B5CF6",
            "explanation": (
                f"Centroid shows pronounced non-monotonic peaks and troughs "
                f"(centroid range {stats[fluct_id]['amplitude']:.2f}, std {stats[fluct_id]['volatility_std']:.2f}) "
                f"without a single sustained upward or downward drift (net shift {stats[fluct_id]['net_change']:+.2f})."
            ),
        },
    }

    for cid, meta in role_meta.items():
        stats[cid].update(meta)

    return stats


def train_clustering_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    save_models: bool = True,
) -> dict[str, Any]:
    """Train the unsupervised K-Means pipeline and compute all analysis artifacts."""
    df = load_dataset(data_path).copy()

    # Step 2: Extract ONLY the 8 weekly distress observations
    weekly_raw = df[WEEK_COLUMNS].to_numpy(dtype=float)

    # Step 3: Center each trajectory around the individual's own 8-week average
    weekly_centered, row_means = center_trajectories(weekly_raw)

    # Step 4: Standardize centered features consistently
    scaler = StandardScaler()
    weekly_scaled = scaler.fit_transform(weekly_centered)

    # Step 5 & 6: Fit K-Means (k=4) and assign cluster IDs
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_SEED, n_init=20)
    cluster_ids = kmeans.fit_predict(weekly_scaled)

    # Step 7: Silhouette Score evaluation
    sil_score = float(silhouette_score(weekly_scaled, cluster_ids))

    # Step 8 & 10: Cluster summaries and automatic centroid-based descriptions
    cluster_info = describe_clusters(df, cluster_ids, scaler, kmeans)

    # Attach cluster assignments to dataframe for downstream analysis/visualization
    df["cluster_id"] = cluster_ids
    df["cluster_name"] = df["cluster_id"].map(lambda c: cluster_info[c]["name"])
    df["mean_distress"] = np.round(row_means.ravel(), 2)

    # Step 9: 2D PCA projection for cluster visualization
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    pca_coords = pca.fit_transform(weekly_scaled)
    df["pca_1"] = pca_coords[:, 0]
    df["pca_2"] = pca_coords[:, 1]

    if save_models:
        models_dir.mkdir(parents=True, exist_ok=True)
        with open(models_dir / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)
        with open(models_dir / "kmeans_model.pkl", "wb") as f:
            pickle.dump(kmeans, f)

    return {
        "df": df,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "pca_explained_variance": pca.explained_variance_ratio_,
        "silhouette_score": sil_score,
        "cluster_info": cluster_info,
        "weekly_raw": weekly_raw,
        "weekly_centered": weekly_centered,
        "weekly_scaled": weekly_scaled,
    }


def load_saved_models(models_dir: Path = DEFAULT_MODELS_DIR) -> tuple[StandardScaler, KMeans]:
    """Load the persisted StandardScaler and fitted KMeans model."""
    scaler_path = models_dir / "scaler.pkl"
    kmeans_path = models_dir / "kmeans_model.pkl"
    if not scaler_path.exists() or not kmeans_path.exists():
        raise FileNotFoundError(
            "Trained model artifacts not found. Run `python model.py` first."
        )
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(kmeans_path, "rb") as f:
        kmeans = pickle.load(f)
    return scaler, kmeans


def predict_individual_trajectory(
    age: Any,
    weekly_scores: list[Any] | np.ndarray,
    scaler: StandardScaler,
    kmeans: KMeans,
    cluster_info: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Assign a single individual's 8-week distress trajectory using the fitted model.

    Uses the exact same trajectory-centering and StandardScaler transformation
    applied during training. Age is validated for display only and never enters
    the clustering model.
    """
    age_int, scores_arr = validate_individual_inputs(age, weekly_scores)

    # Identical preprocessing to training pipeline
    centered, row_mean = center_trajectories(scores_arr)
    scaled = scaler.transform(centered)

    # Predict nearest cluster using already-fitted K-Means
    cluster_id = int(kmeans.predict(scaled)[0])
    distances = kmeans.transform(scaled)[0]
    assigned = cluster_info[cluster_id]

    # Compute individual shape diagnostics for transparent explanation
    weeks_idx = np.arange(N_WEEKS, dtype=float)
    ind_slope = float(np.polyfit(weeks_idx, centered[0], 1)[0])
    ind_net = float(scores_arr[-1] - scores_arr[0])
    ind_range = float(np.max(scores_arr) - np.min(scores_arr))
    ind_std = float(np.std(scores_arr))

    # Distance gap to second-closest cluster centroid
    sorted_dists = np.sort(distances)
    margin = float(sorted_dists[1] - sorted_dists[0])

    explanation = (
        f"After centering around your 8-week average ({float(row_mean[0, 0]):.2f}), "
        f"your trajectory has a weekly trend of {ind_slope:+.2f}/week (net change {ind_net:+.2f}) "
        f"and a score spread of {ind_range:.2f} (std {ind_std:.2f}). "
        f"In standardized shape space, this aligns most closely with Cluster {cluster_id} "
        f"({assigned['name']}), at centroid distance {distances[cluster_id]:.2f} "
        f"(margin of {margin:.2f} over the next closest cluster)."
    )

    return {
        "age": age_int,
        "weekly_scores": scores_arr,
        "centered_scores": centered[0],
        "individual_mean": float(row_mean[0, 0]),
        "cluster_id": cluster_id,
        "cluster_name": assigned["name"],
        "cluster_color": assigned["color"],
        "cluster_avg_trajectory": assigned["raw_avg_trajectory"],
        "cluster_centroid_centered": assigned["centroid_centered"],
        "cluster_description": assigned["explanation"],
        "centroid_distances": distances,
        "individual_slope": ind_slope,
        "individual_net_change": ind_net,
        "individual_range": ind_range,
        "explanation": explanation,
    }


def compute_outcome_analysis(
    df: pd.DataFrame, cluster_info: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    """Compare synthetic follow-up outcomes across the discovered trajectory clusters."""
    rows = []
    for cid, meta in sorted(cluster_info.items()):
        sub = df.loc[df["cluster_id"] == cid, "follow_up_outcome"]
        rows.append(
            {
                "Cluster ID": cid,
                "Trajectory Pattern": meta["name"],
                "Individuals": int(len(sub)),
                "Share (%)": round(meta["percentage"], 1),
                "Avg Follow-Up Outcome": round(float(sub.mean()), 2),
                "Std Dev": round(float(sub.std()), 2),
                "Median Outcome": round(float(sub.median()), 2),
                "Min": round(float(sub.min()), 2),
                "Max": round(float(sub.max()), 2),
            }
        )
    summary_df = pd.DataFrame(rows).sort_values("Avg Follow-Up Outcome", ascending=False).reset_index(drop=True)
    max_mean = float(summary_df["Avg Follow-Up Outcome"].max())
    min_mean = float(summary_df["Avg Follow-Up Outcome"].min())
    highest_group = str(summary_df.iloc[0]["Trajectory Pattern"])
    lowest_group = str(summary_df.iloc[-1]["Trajectory Pattern"])

    # Compute proportion of outcome variance explained by cluster membership (eta-squared)
    grand_mean = float(df["follow_up_outcome"].mean())
    ss_total = float(((df["follow_up_outcome"] - grand_mean) ** 2).sum())
    ss_between = 0.0
    for cid in cluster_info:
        grp = df.loc[df["cluster_id"] == cid, "follow_up_outcome"]
        ss_between += len(grp) * float((grp.mean() - grand_mean) ** 2)
    eta_squared = ss_between / ss_total if ss_total > 0 else 0.0

    return {
        "summary_df": summary_df,
        "outcome_spread": round(max_mean - min_mean, 2),
        "highest_group": highest_group,
        "highest_mean": max_mean,
        "lowest_group": lowest_group,
        "lowest_mean": min_mean,
        "eta_squared": round(eta_squared, 3),
    }


def compute_earliest_separable_timepoint(
    weekly_raw: np.ndarray,
    threshold: float = SEPARATION_THRESHOLD,
) -> dict[str, Any]:
    """Progressively cluster using weeks 1..k (k=2..8) to find earliest separation."""
    records = []
    earliest_week = None

    for k_weeks in range(2, N_WEEKS + 1):
        subset = weekly_raw[:, :k_weeks]
        centered_w, _ = center_trajectories(subset)

        # Handle edge case of zero-variance features
        if np.allclose(centered_w, 0.0):
            records.append(
                {
                    "weeks_included": k_weeks,
                    "label": f"Weeks 1–{k_weeks}",
                    "silhouette_score": np.nan,
                    "n_distinct_clusters": 1,
                    "status": "Zero-variance centered features; Silhouette undefined",
                }
            )
            continue

        scaler_w = StandardScaler()
        scaled_w = scaler_w.fit_transform(centered_w)
        kmeans_w = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_SEED, n_init=20)
        labels_w = kmeans_w.fit_predict(scaled_w)
        n_unique = int(len(np.unique(labels_w)))

        if n_unique < 2 or n_unique >= len(scaled_w):
            sil_w = np.nan
            status = f"Only {n_unique} distinct cluster(s); Silhouette undefined"
        else:
            sil_w = float(silhouette_score(scaled_w, labels_w))
            meets = sil_w >= threshold
            status = "Meets threshold" if meets else "Below threshold"
            if meets and earliest_week is None:
                earliest_week = k_weeks

        records.append(
            {
                "weeks_included": k_weeks,
                "label": f"Weeks 1–{k_weeks}",
                "silhouette_score": round(sil_w, 4) if not np.isnan(sil_w) else np.nan,
                "n_distinct_clusters": n_unique,
                "status": status,
            }
        )

    results_df = pd.DataFrame(records)
    return {
        "results_df": results_df,
        "threshold": threshold,
        "earliest_week": earliest_week,
    }


def compute_baseline_comparison(
    df: pd.DataFrame, cluster_info: dict[int, dict[str, Any]]
) -> dict[str, Any]:
    """Compare mandatory Week-8 current-score quantile grouping vs trajectory clustering."""
    comp_df = df.copy()
    labels = ["Low Distress", "Medium Distress", "High Distress"]
    try:
        comp_df["baseline_group"] = pd.qcut(
            comp_df["week_8"], q=3, labels=labels
        )
    except ValueError:
        comp_df["baseline_group"] = pd.qcut(
            comp_df["week_8"].rank(method="first"), q=3, labels=labels
        )

    baseline_counts = (
        comp_df["baseline_group"]
        .value_counts()
        .reindex(labels)
        .reset_index()
    )
    baseline_counts.columns = ["Baseline Group", "Individuals"]
    baseline_counts["Share (%)"] = (100.0 * baseline_counts["Individuals"] / len(comp_df)).round(1)

    # Outcome statistics per baseline group
    baseline_outcomes = (
        comp_df.groupby("baseline_group", observed=False)["follow_up_outcome"]
        .agg(["count", "mean", "std", "median"])
        .reindex(labels)
        .reset_index()
    )
    baseline_outcomes.columns = ["Baseline Group", "Individuals", "Avg Follow-Up Outcome", "Std Dev", "Median Outcome"]
    baseline_outcomes["Avg Follow-Up Outcome"] = baseline_outcomes["Avg Follow-Up Outcome"].round(2)
    baseline_outcomes["Std Dev"] = baseline_outcomes["Std Dev"].round(2)
    baseline_outcomes["Median Outcome"] = baseline_outcomes["Median Outcome"].round(2)

    # Cross-tabulation: Baseline Group (Week 8 score) vs Trajectory Cluster
    crosstab = pd.crosstab(comp_df["baseline_group"], comp_df["cluster_name"]).reindex(labels)

    # Outcome variance explained by baseline vs trajectory clustering
    grand_mean = float(comp_df["follow_up_outcome"].mean())
    ss_total = float(((comp_df["follow_up_outcome"] - grand_mean) ** 2).sum())

    ss_base = sum(
        len(g) * float((g.mean() - grand_mean) ** 2)
        for _, g in comp_df.groupby("baseline_group", observed=False)["follow_up_outcome"]
    )
    ss_traj = sum(
        len(g) * float((g.mean() - grand_mean) ** 2)
        for _, g in comp_df.groupby("cluster_id")["follow_up_outcome"]
    )
    base_eta2 = ss_base / ss_total if ss_total > 0 else 0.0
    traj_eta2 = ss_traj / ss_total if ss_total > 0 else 0.0

    # Find concrete example individuals with similar Medium Week-8 scores (~4.5 to 5.8)
    # belonging to different trajectory clusters
    mid_band = comp_df[(comp_df["week_8"] >= 4.5) & (comp_df["week_8"] <= 5.8)]
    example_rows = []
    for cname in mid_band["cluster_name"].unique():
        sample = mid_band[mid_band["cluster_name"] == cname].iloc[0]
        example_rows.append(sample)
    examples_df = pd.DataFrame(example_rows)

    return {
        "df": comp_df,
        "baseline_counts": baseline_counts,
        "baseline_outcomes": baseline_outcomes,
        "crosstab": crosstab,
        "baseline_eta_squared": round(base_eta2, 3),
        "trajectory_eta_squared": round(traj_eta2, 3),
        "examples_df": examples_df,
    }


if __name__ == "__main__":
    results = train_clustering_pipeline(save_models=True)
    print("K-Means Clustering Pipeline Completed")
    print(f"Silhouette Score (8 weeks, k=4): {results['silhouette_score']:.4f}")
    print("\nDiscovered Clusters (automatically labeled from centroids):")
    for cid, info in sorted(results["cluster_info"].items()):
        print(
            f"  Cluster {cid}: {info['name']} | "
            f"n={info['size']} ({info['percentage']:.1f}%) | "
            f"Slope={info['slope']:+.3f} | Net={info['net_change']:+.2f}"
        )

    outcome_res = compute_outcome_analysis(results["df"], results["cluster_info"])
    print("\nOutcome Separation Analysis (synthetic follow-up outcome):")
    print(outcome_res["summary_df"].to_string(index=False))
    print(f"Outcome Spread: {outcome_res['outcome_spread']:.2f} | Eta-squared: {outcome_res['eta_squared']:.3f}")

    earliest_res = compute_earliest_separable_timepoint(results["weekly_raw"])
    print("\nEarliest Separable Timepoint Analysis:")
    print(earliest_res["results_df"].to_string(index=False))
    print(f"Earliest week >= {earliest_res['threshold']}: Week {earliest_res['earliest_week']}")

    base_res = compute_baseline_comparison(results["df"], results["cluster_info"])
    print("\nBaseline Quantile vs Trajectory Crosstab:")
    print(base_res["crosstab"].to_string())
    print(
        f"\nOutcome Variance Explained (Eta-squared): "
        f"Week-8 Baseline = {base_res['baseline_eta_squared']:.3f} vs "
        f"Trajectory Clusters = {base_res['trajectory_eta_squared']:.3f}"
    )
