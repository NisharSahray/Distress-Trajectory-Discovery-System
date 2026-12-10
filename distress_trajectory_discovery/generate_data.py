"""Synthetic dataset generator for Distress Trajectory Discovery.

Generates a self-contained, reproducible dataset of ~500 synthetic individuals
with 8 weekly distress observations (0-10 scale), age (18-80), four underlying
trajectory patterns (retained for internal reference only, never used in K-Means),
and a synthetic follow-up outcome score (excluded from model training).
"""

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_INDIVIDUALS = 500
N_WEEKS = 8

PATTERN_NAMES = [
    "Stable Low Distress",
    "Increasing Distress",
    "Decreasing Distress",
    "Fluctuating Distress",
]


def _generate_individual_trajectory(pattern: str, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Generate 8 weekly distress scores (0-10) and a simulated follow-up outcome."""
    weeks = np.arange(N_WEEKS, dtype=float)

    if pattern == "Stable Low Distress":
        # Consistently low distress with minor week-to-week variability
        baseline = rng.uniform(1.2, 3.0)
        drift = rng.normal(0.0, 0.04) * weeks
        noise = rng.normal(0.0, 0.28, size=N_WEEKS)
        scores = baseline + drift + noise
        outcome = 18.0 + 4.0 * np.mean(scores) + rng.normal(0.0, 5.5)

    elif pattern == "Increasing Distress":
        # Starts low-to-moderate and escalates steadily across 8 weeks
        start = rng.uniform(1.5, 3.4)
        total_increase = rng.uniform(3.6, 5.6)
        curve_power = rng.uniform(0.85, 1.25)
        trend = total_increase * ((weeks / (N_WEEKS - 1)) ** curve_power)
        noise = rng.normal(0.0, 0.32, size=N_WEEKS)
        scores = start + trend + noise
        # Higher follow-up burden reflecting escalating trajectory
        outcome = 62.0 + 2.4 * scores[-1] + rng.normal(0.0, 6.0)

    elif pattern == "Decreasing Distress":
        # Starts elevated and recovers progressively across 8 weeks
        start = rng.uniform(6.4, 8.8)
        total_decrease = rng.uniform(3.6, 5.6)
        curve_power = rng.uniform(0.80, 1.25)
        trend = -total_decrease * ((weeks / (N_WEEKS - 1)) ** curve_power)
        noise = rng.normal(0.0, 0.32, size=N_WEEKS)
        scores = start + trend + noise
        # Lower follow-up burden reflecting recovery trajectory
        outcome = 22.0 + 2.5 * scores[-1] + rng.normal(0.0, 6.0)

    elif pattern == "Fluctuating Distress":
        # Episodic multi-peak oscillations with high week-to-week volatility
        # Coherent two-peak episodic wave with individual amplitude/phase jitter
        # so the trajectory shape is genuinely non-monotonic and distinct.
        baseline = rng.uniform(4.2, 6.0)
        amplitude = rng.uniform(1.7, 2.6)
        phase = rng.normal(0.0, 0.25)
        wave = amplitude * np.sin(2.0 * np.pi * (weeks / 3.8) + phase)
        noise = rng.normal(0.0, 0.30, size=N_WEEKS)
        scores = baseline + wave + noise
        # Moderate-to-elevated follow-up burden reflecting instability
        outcome = 46.0 + 2.2 * np.std(scores) + 1.5 * np.mean(scores) + rng.normal(0.0, 6.0)

    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    scores = np.round(np.clip(scores, 0.0, 10.0), 2)
    outcome = float(np.round(np.clip(outcome, 0.0, 100.0), 2))
    return scores, outcome


def generate_dataset(
    n_individuals: int = N_INDIVIDUALS,
    seed: int = RANDOM_SEED,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Create and optionally save the synthetic distress trajectory dataset."""
    rng = np.random.default_rng(seed)

    # Balanced-with-realistic-variation proportions across the 4 synthetic patterns
    weights = np.array([0.27, 0.25, 0.25, 0.23])
    counts = rng.multinomial(n_individuals, weights)
    patterns = []
    for pattern_name, count in zip(PATTERN_NAMES, counts):
        patterns.extend([pattern_name] * int(count))
    rng.shuffle(patterns)

    records = []
    for idx, pattern in enumerate(patterns, start=1):
        age = int(rng.integers(18, 81))
        scores, outcome = _generate_individual_trajectory(pattern, rng)
        row = {
            "individual_id": f"IND_{idx:03d}",
            "age": age,
        }
        for w in range(N_WEEKS):
            row[f"week_{w + 1}"] = float(scores[w])
        row["follow_up_outcome"] = outcome
        row["synthetic_pattern"] = pattern
        records.append(row)

    df = pd.DataFrame(records)

    # Strict validation checks
    assert len(df) == n_individuals, f"Expected {n_individuals} rows, got {len(df)}"
    assert df.isna().sum().sum() == 0, "Generated dataset must not contain missing values"
    week_cols = [f"week_{w}" for w in range(1, N_WEEKS + 1)]
    assert (df[week_cols].values >= 0.0).all() and (df[week_cols].values <= 10.0).all()
    assert df["age"].between(18, 80).all()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    csv_path = project_root / "data" / "distress_trajectory_data.csv"
    generated_df = generate_dataset(output_path=csv_path)
    print(f"Dataset generated successfully: {csv_path}")
    print(f"Total individuals: {len(generated_df)}")
    print("\nSynthetic pattern distribution (internal validation only):")
    print(generated_df["synthetic_pattern"].value_counts().to_string())
    print("\nSummary of weekly scores (min / max):")
    week_cols = [f"week_{w}" for w in range(1, N_WEEKS + 1)]
    print(f"Min: {generated_df[week_cols].min().min():.2f}, Max: {generated_df[week_cols].max().max():.2f}")
    print(f"Missing values: {int(generated_df.isna().sum().sum())}")
