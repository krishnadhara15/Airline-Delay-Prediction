"""Synthetic flight records matching the resume project schema."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

CARRIERS = [f"C{i:02d}" for i in range(1, 16)]
AIRPORTS = [f"APT{i:02d}" for i in range(1, 31)]

# Interview-ready drivers: carrier reliability, hub congestion, peak hours.
CARRIER_DELAY_BIAS = {c: 0.05 + 0.04 * (i % 5) for i, c in enumerate(CARRIERS)}
HUB_CONGESTION = {a: 0.08 + 0.05 * (i % 7) for i, a in enumerate(AIRPORTS)}


def _risk_score(frame: pd.DataFrame) -> np.ndarray:
    peak_hour = frame["scheduled_dep_hour"].isin([7, 8, 17, 18, 19]).to_numpy(dtype=float)
    carrier = frame["carrier"].map(CARRIER_DELAY_BIAS).to_numpy()
    origin = frame["origin"].map(HUB_CONGESTION).to_numpy()
    return (
        0.45 * carrier
        + 0.35 * origin
        + 0.30 * frame["weather_risk"].to_numpy()
        + 0.20 * peak_hour
        + 0.08 * (frame["distance"].to_numpy() / 2800)
        + 0.05 * frame["month"].isin([12, 1, 2, 6, 7]).to_numpy(dtype=float)
    )


def generate_flight_data(n_rows: int, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Simulate cleaned BTS-style records with ~18% delayed flights."""
    rng = np.random.default_rng(seed)

    carriers = rng.choice(CARRIERS, n_rows)
    origins = rng.choice(AIRPORTS, n_rows)
    dests = rng.choice(AIRPORTS, n_rows)
    same_airport = origins == dests
    dests[same_airport] = rng.choice(AIRPORTS, same_airport.sum())

    frame = pd.DataFrame(
        {
            "carrier": carriers,
            "origin": origins,
            "dest": dests,
            "month": rng.integers(1, 13, n_rows),
            "day_of_week": rng.integers(0, 7, n_rows),
            "scheduled_dep_hour": rng.integers(5, 24, n_rows),
            "scheduled_arr_hour": rng.integers(6, 24, n_rows),
            "distance": rng.integers(200, 2800, n_rows),
            "weather_risk": rng.uniform(0, 1, n_rows),
            "origin_congestion": np.array([HUB_CONGESTION[o] for o in origins]),
        }
    )

    score = _risk_score(frame) + rng.normal(0, 0.04, n_rows)
    cutoff = np.quantile(score, 0.82)
    frame["delayed"] = (score >= cutoff).astype(int)
    return frame


def load_or_generate(
    n_rows: int = config.TARGET_RECORDS,
    seed: int = config.RANDOM_STATE,
    refresh: bool = False,
) -> pd.DataFrame:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if not refresh and config.DATA_PATH.exists():
        df = pd.read_parquet(config.DATA_PATH)
        if len(df) >= n_rows:
            return df.head(n_rows).reset_index(drop=True)

    df = generate_flight_data(n_rows, seed=seed)
    df.to_parquet(config.DATA_PATH, index=False)
    return df
